import unittest as u

from optimizer.executor import Layout, load_b, rank_supported, realize
from optimizer.policy import Trial, choose, credit, evidence, release, select


def x(i, us=50, b=38, **kw):
    return Trial(
        str(i), "s", str(i), kernel=(us,) * 5, reference=(b,) * 5, shared="True", **kw
    )


class Tests(u.TestCase):
    def test_conflict(self):
        d = choose([x(1), x(2, 70, 60)])
        self.assertEqual(
            (d["best"], d["parent"], d["reason"]), ("2", "1", "conflicting_signs")
        )

    def test_finish(self):
        self.assertEqual(choose([x(1), x(2), x(3)])["action"], "finish")

    def test_fail(self):
        self.assertEqual(choose([x(1, error="api")])["action"], "hold")

    def test_repair(self):
        d = choose([x(1), x(2, error="misaligned", repair="guarded_scalar_tail")])
        self.assertEqual(d["parent"], "2")
        self.assertEqual(d["best"], "1")

    def test_duplicate_error(self):
        t = lambda i: x(i, error="misaligned", repair="guarded_scalar_tail")
        self.assertEqual(choose([t(1), t(2)])["action"], "safe_baseline")

    def test_unverified(self):
        d = choose([x(1), x(2, error="misaligned")])
        self.assertEqual(d["parent"], "1")
        self.assertFalse(release(d, {}))

    def test_duplicate_hash(self):
        a = x(1)
        b = Trial("2", "s", "1", kernel=(49,) * 5, reference=(40,) * 5)
        d = choose([a])
        self.assertEqual(credit(a, b, d, {}, True, [(50, 40, True)] * 3), "abstain")

    def test_knowledge(self):
        d = choose([x(1)])
        proof = {k: True for k in d["required_checks"].split("|")}
        for vals, confirmed, expect in [
            ([(50, 40, True)] * 3, True, "positive_review"),
            ([(50, 55, True)] * 3, True, "negative_review"),
            ([(50, 40, True)] * 2, True, "abstain"),
            ([(50, 40, False)] * 3, True, "abstain"),
            ([(50, 40, True)] * 3, False, "abstain"),
        ]:
            self.assertEqual(credit(x(1), x(2), d, proof, confirmed, vals), expect)

    def test_budget(self):
        p = [{"id": str(i), "session": i // 2, "priority": 10 - i} for i in range(4)]
        self.assertEqual([a["id"] for a in select(p, 2)], ["0", "2"])
        self.assertEqual(select(p, 0), [])
        with self.assertRaises(ValueError):
            select(p, -1)

    def test_clock(self):
        self.assertEqual(evidence(x(1, 50, 80), [35] * 6)["priority"], 0.7)
        self.assertIn("cold_start", evidence(x(1), [])["flags"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            x(1, float("nan"))
        with self.assertRaises(ValueError):
            Trial("x", "s", "h")

    def test_vector(self):
        for n in (1, 3, 4, 65, 68, 512):
            for offset in (0, 4, 8, 12):
                l = Layout(65, n, 65, n, offset, 0)
                for i in (0, 1, 64, 65):
                    for j in range(-1, n + 1):
                        v = load_b(l, i, j)
                        if not (0 <= j < n and i < 65):
                            self.assertEqual(v, 0)
                        elif v == 4:
                            self.assertLessEqual(j + v, n)
                            self.assertEqual((offset + 4 * (i * n + j)) % 16, 0)
                        else:
                            self.assertEqual(v, 1)
        self.assertEqual(load_b(Layout(2, 8, 8, 8, 0, None), 0, 0), 1)

    def test_resources(self):
        l = Layout(512, 512, 512, 512, 0, 0)
        d = choose([x(1)])
        r = {
            "block_m": 64,
            "block_n": 64,
            "tile_k": 16,
            "thread_m": 4,
            "thread_n": 4,
            "threads_limit": 1024,
            "smem_limit": 49152,
            "smem_bytes": 8192,
            "register_limit": 255,
        }
        self.assertIsNone(realize(d, l, {}))
        self.assertEqual(realize(d, l, r)["threads"], 128)
        self.assertIsNone(realize(d, l, dict(r, smem_limit=4096)))

    def test_rank(self):
        opt = {
            "id": "a",
            "safe": True,
            "tried": False,
            "cost": 1,
            "source": "static",
            "confirmed_wins": 1,
            "observations": 4,
        }
        self.assertEqual(
            rank_supported([opt, dict(opt, id="b", source="profile", safe=None)], 1),
            opt,
        )
        self.assertIsNone(rank_supported([opt], 0))


if __name__ == "__main__":
    u.main()
