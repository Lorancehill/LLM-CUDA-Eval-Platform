import os
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from optimizer import feature_probe as fp
from optimizer import multi as m
from optimizer import shape_run, trio
from optimizer import unified as u
from optimizer.unified_report import ablate


class UnifiedTests(unittest.TestCase):
    def test_frozen_schedule(self):
        self.assertEqual(len(set(u.SIZES)), 24)
        self.assertTrue(
            set(u.SIZES).isdisjoint(m.SIZES + m.THIN + shape_run.SIZES + trio.SIZES)
        )
        seen = Counter()
        position = Counter()
        for i, (p, g) in enumerate(u.schedule()):
            self.assertEqual(len({u.pool(p, s) for s in g}), 1)
            seen.update((p, s) for s in g)
            position[p, i % 4] += len(g)
        self.assertEqual(seen, Counter((p, s) for p in u.POLICIES for s in u.SIZES))
        self.assertEqual(set(position.values()), {6})
        for s in u.SIZES[:16]:
            self.assertEqual(u.pool("padding", s), u.pool("direction", s))
        for s in u.SIZES[16:]:
            self.assertEqual(u.pool("padding", s)[-1], "grow")

    def test_dispatch(self):
        self.assertEqual(list(u.drivers()), [8])
        src = u.drivers()[8]
        for token in (
            "switch(selected[arm])",
            "if(!select_arms())",
            "outputs[j] = all_outputs[i]",
        ):
            self.assertIn(token, src)
        with self.assertRaises(ValueError):
            m.program(4, runtime=True)
        self.assertNotIn("GEMM_ARMS", m.program(8))

    @unittest.skipUnless(shutil.which("g++"), "requires a host C++ compiler")
    def test_runtime_mapping(self):
        source = Path(m.__file__).with_name("runtime.cuh")
        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / "check"
            code = """const char *all_outputs[]={"0","1","2","3","4","5","6","7"};
#include "runtime.cuh"
#include <cstdio>
int main(){
 if(!select_arms()) return 91;
 for(int i=0;i<ARM_COUNT;i++){
   if(selected[i]!=outputs[i][0]-'0') return 92;
   printf("%d",selected[i]);
 }
}"""
            subprocess.run(
                ["g++", "-x", "c++", "-I", str(source.parent), "-", "-o", binary],
                input=code,
                text=True,
                check=True,
            )
            for ids in (
                "",
                "11",
                "133",
                "238",
                "123456",
                "abc",
                "134",
                "135",
                "01234567",
                "73421",
            ):
                r = subprocess.run(
                    [binary],
                    env={**os.environ, "GEMM_ARMS": ids},
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if ids in ("134", "135", "01234567", "73421"):
                    self.assertEqual((r.returncode, r.stdout), (0, ids))
                else:
                    self.assertEqual(r.returncode, 91)

    def test_feature_probe(self):
        ref = {"us": {a: 1 if a == "half_n" else 2 for a in m.ARMS}}
        row = {"forward": ref, "reverse": ref}
        predictions = fp.predict({s: row for s in trio.SIZES})
        for r in predictions.values():
            for x in r.values():
                self.assertEqual(x["extra"], "half_n")
                self.assertTrue(set(x["neighbors"]).issubset(trio.SIZES))
        results = ablate({s: row for s in u.SIZES}, predictions)
        self.assertEqual(results["none"]["forward"]["mean"], 0)
