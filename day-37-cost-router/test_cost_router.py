"""Tests for cost_router.py. Run: python3 -m unittest test_cost_router -v"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cost_router as cr


def perfect_models():
    """Catalogue where every model always succeeds and is always confident,
    so routing decisions are observable through cost alone."""
    def m(price_in, price_out, latency):
        return cr.Model("m", price_in, price_out, latency,
                        {"easy": 1.0, "medium": 1.0, "hard": 1.0},
                        {"easy": 1.0, "medium": 1.0, "hard": 1.0})
    return {"small": m(0.15, 0.6, 12),
            "standard": m(1.0, 4.0, 25),
            "flagship": m(5.0, 20.0, 60)}


class TestCostMath(unittest.TestCase):
    def test_call_cost_uses_input_and_output_rates(self):
        model = cr.Model("m", 2.0, 8.0, 10, {}, {})
        # 1,000,000 in + 500,000 out = $2 + $4
        self.assertAlmostEqual(model.call_cost(1_000_000, 500_000), 6.0)

    def test_call_latency_scales_with_tokens(self):
        model = cr.Model("m", 1.0, 1.0, 10, {}, {})
        self.assertAlmostEqual(model.call_latency_ms(1000, 1000), 20.0)
        self.assertAlmostEqual(model.call_latency_ms(0, 0), 0.0)


class TestCatalogueLoading(unittest.TestCase):
    def _write(self, data):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            json.dump(data, fh)
        return path

    def _spec(self, **over):
        spec = {"price_in_per_m": 1.0, "price_out_per_m": 2.0,
                "latency_ms_per_1k": 10,
                "success": {"easy": 0.9, "medium": 0.8, "hard": 0.7},
                "confidence": {"easy": 0.9, "medium": 0.8, "hard": 0.7}}
        spec.update(over)
        return spec

    def test_missing_tier_rejected(self):
        path = self._write({"models": {"small": self._spec(),
                                       "standard": self._spec()}})
        with self.assertRaises(ValueError):
            cr.load_models(path)
        os.unlink(path)

    def test_missing_difficulty_rejected(self):
        bad = self._spec()
        del bad["success"]["hard"]
        path = self._write({"models": {"small": self._spec(),
                                       "standard": self._spec(),
                                       "flagship": bad}})
        with self.assertRaises(ValueError):
            cr.load_models(path)
        os.unlink(path)

    def test_shipped_catalogue_loads(self):
        here = os.path.dirname(os.path.abspath(__file__))
        models = cr.load_models(os.path.join(here, "models.json"))
        self.assertEqual(set(models), {"small", "standard", "flagship"})


class TestWorkload(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = cr.generate_workload(200, 0.25, 7)
        b = cr.generate_workload(200, 0.25, 7)
        self.assertEqual([(t.difficulty, t.in_tokens, t.prompt_id)
                          for t in a],
                         [(t.difficulty, t.in_tokens, t.prompt_id)
                          for t in b])

    def test_difficulty_mix_roughly_matches_weights(self):
        tasks = cr.generate_workload(2000, 0.0, 1)
        counts = {d: sum(1 for t in tasks if t.difficulty == d)
                  for d in ("easy", "medium", "hard")}
        self.assertAlmostEqual(counts["easy"] / 2000, 0.50, delta=0.03)
        self.assertAlmostEqual(counts["medium"] / 2000, 0.30, delta=0.03)
        self.assertAlmostEqual(counts["hard"] / 2000, 0.20, delta=0.03)

    def test_repeats_share_prompt_id(self):
        tasks = cr.generate_workload(500, 1.0, 3)
        self.assertLess(len({t.prompt_id for t in tasks}), 500)

    def test_no_repeats_without_repeat_rate(self):
        tasks = cr.generate_workload(100, 0.0, 3)
        self.assertEqual(len({t.prompt_id for t in tasks}), 100)

    def test_invalid_args_rejected(self):
        with self.assertRaises(ValueError):
            cr.generate_workload(-1, 0.25, 1)
        with self.assertRaises(ValueError):
            cr.generate_workload(10, 1.5, 1)


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.models = perfect_models()
        self.task = lambda diff: cr.Task(
            0, diff, 1000, 500, "prompt-0")

    def test_tier_router_picks_small_for_easy(self):
        import random
        cost, _, ok, calls, hit = cr._run_one(
            "tier-router", self.task("easy"), self.models, random.Random(0),
            set())
        self.assertTrue(ok)
        self.assertEqual(calls, 1)
        self.assertAlmostEqual(cost, self.models["small"].call_cost(1000, 500))

    def test_tier_router_picks_flagship_for_hard(self):
        import random
        cost, _, ok, calls, _ = cr._run_one(
            "tier-router", self.task("hard"), self.models, random.Random(0),
            set())
        self.assertAlmostEqual(
            cost, self.models["flagship"].call_cost(1000, 500))

    def test_cascade_confident_makes_one_call(self):
        import random
        _, _, ok, calls, _ = cr._run_one(
            "cascade", self.task("hard"), self.models, random.Random(0), set())
        self.assertEqual(calls, 1)
        self.assertTrue(ok)

    def test_cascade_unconfident_escalates_through_all_tiers(self):
        import random
        models = perfect_models()
        for m in models.values():
            m.confidence = {"easy": 0.0, "medium": 0.0, "hard": 0.0}
        cost, _, ok, calls, _ = cr._run_one(
            "cascade", self.task("hard"), models, random.Random(0), set())
        self.assertEqual(calls, 3)
        self.assertTrue(ok)
        expected = sum(m.call_cost(1000, 500) for m in models.values())
        self.assertAlmostEqual(cost, expected)

    def test_cache_router_serves_repeat_from_cache(self):
        import random
        cr.CACHE_HIT_PROBABILITY = 1.0
        try:
            cache = set()
            rng = random.Random(0)
            _, _, ok1, _, hit1 = cr._run_one(
                "cache-router", self.task("easy"), self.models, rng, cache)
            self.assertFalse(hit1)
            self.assertTrue(ok1)
            cost2, lat2, ok2, calls2, hit2 = cr._run_one(
                "cache-router", self.task("easy"), self.models, rng, cache)
            self.assertTrue(hit2)
            self.assertEqual(calls2, 0)
            self.assertAlmostEqual(cost2, cr.CACHE_COST_PER_HIT)
            self.assertAlmostEqual(lat2, cr.CACHE_LATENCY_MS)
        finally:
            cr.CACHE_HIT_PROBABILITY = 0.85

    def test_unknown_strategy_rejected(self):
        import random
        with self.assertRaises(ValueError):
            cr._run_one("nope", self.task("easy"), self.models,
                        random.Random(0), set())


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.models = cr.load_models(os.path.join(here, "models.json"))
        self.tasks = cr.generate_workload(1000, 0.25, 42)

    def test_same_seed_same_result(self):
        a = cr.run_strategy("tier-router", self.tasks, self.models, 42)
        b = cr.run_strategy("tier-router", self.tasks, self.models, 42)
        self.assertEqual(a, b)

    def test_cheap_only_fails_quality_floor_flagship_passes(self):
        report = cr.evaluate(self.tasks, self.models, 42, 0.90)
        by_name = {r["strategy"]: r for r in report["strategies"]}
        self.assertEqual(by_name["cheap-only"]["verdict"], "FAIL")
        self.assertEqual(by_name["flagship-only"]["verdict"], "PASS")
        self.assertLess(by_name["cheap-only"]["success_rate"], 0.90)
        self.assertGreaterEqual(by_name["flagship-only"]["success_rate"], 0.90)

    def test_recommended_is_cheapest_passing_strategy(self):
        report = cr.evaluate(self.tasks, self.models, 42, 0.90)
        self.assertIsNotNone(report["recommended"])
        passing = [r for r in report["strategies"] if r["verdict"] == "PASS"]
        cheapest = min(passing, key=lambda r: r["cost_per_completed"])
        self.assertEqual(report["recommended"], cheapest["strategy"])
        # ... and it must actually save money vs flagship-only
        self.assertLess(cheapest["cost_per_completed"],
                        report["baseline_cost_per_completed"])

    def test_router_beats_flagship_on_cost_per_completed(self):
        report = cr.evaluate(self.tasks, self.models, 42, 0.90)
        by_name = {r["strategy"]: r for r in report["strategies"]}
        self.assertLess(by_name["tier-router"]["cost_per_completed"],
                        by_name["flagship-only"]["cost_per_completed"])
        self.assertGreater(
            by_name["cache-router"]["saving_vs_flagship_pct"], 0.0)

    def test_empty_workload_does_not_crash(self):
        result = cr.run_strategy("tier-router", [], self.models, 42)
        self.assertEqual(result["total_cost"], 0.0)
        self.assertIsNone(result["cost_per_completed"])
        self.assertEqual(result["success_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
