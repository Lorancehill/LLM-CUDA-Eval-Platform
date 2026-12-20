import unittest
from collections import Counter

from optimizer import device_tiles as dev
from optimizer import hardware as h
from optimizer.hardware_report import crossings, passes


def capacities():
    return dev.parse(
        "\n".join(
            f"{a} 26 {resident} {dev.layout(a)[-1]} 1536 64 8192"
            for a, resident in zip(h.m.ARMS, (4, 4, 6, 5, 8, 8, 16, 4), strict=True)
        )
    )


class HardwareTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(dev.layout("small"), (32, 32, 16, 64))
        self.assertEqual(dev.layout("both"), (64, 64, 32, 128))
        self.assertEqual(
            dev.program(h.SIZES).count("cudaOccupancyMaxActiveBlocksPerMultiprocessor"),
            8,
        )
        with self.assertRaises(ValueError):
            dev.parse("small 26 1 128 1536 32 2048")

    def test_first_wave_boundary(self):
        cap = capacities()
        self.assertIn(("deep_k", "3328x94x512", "3392x94x512"), set(crossings(cap)))
        left = h.geometry("3328x94x512", "deep_k", cap["deep_k"])
        right = h.geometry("3392x94x512", "deep_k", cap["deep_k"])
        self.assertEqual(left["fill"], 1)
        self.assertEqual(right["waves"], 2)
        self.assertAlmostEqual(right["fill"], 106 / 208)
        self.assertAlmostEqual(left["occupancy_limit"], 2 / 3)
        self.assertEqual(left["tile"], right["tile"])

    def test_models_and_budget(self):
        times = {a: i + 1 for i, a in enumerate(h.m.ARMS)}
        refs = {o: {"us": times} for o in h.ORDERS}
        study = h.Study({s: refs for s in h.m.SIZES}, capacities())
        seen = Counter()
        for p, g in study.schedule():
            self.assertEqual(len({study.pool(p, s) for s in g}), 1)
            for s in g:
                self.assertEqual(len(study.pool(p, s)), 3)
                seen[p, s] += 1
        self.assertEqual(seen, Counter((p, s) for p in h.POLICIES for s in h.SIZES))
        for model in study.models.values():
            for s, r in model.items():
                self.assertEqual(r["ranking"][0], "keep")
                self.assertNotIn(s, r["neighbors"])

    def test_gate(self):
        summary = {
            p: {o: {"worst": 2, "mean": float(p != "hardware")} for o in h.ORDERS}
            for p in h.POLICIES
        }
        self.assertTrue(passes(summary))
        summary["hardware"]["reverse"]["worst"] = 2.001
        self.assertFalse(passes(summary))

    def test_matched_extra_rows(self):
        from optimizer import hardware_control as control

        code = control.drivers()[h.m.ROW_CONTROL]
        self.assertEqual(code.count("__global__ void matmul("), 4)
        self.assertEqual(code.count(" / BM + 64 / BM);"), 4)
        for arm in control.EDGES:
            self.assertIn(arm + "::matmul<<<", code)
