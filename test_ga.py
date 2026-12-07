"""Test suite for the GA scheduler.

Run with:   python -m unittest -v test_ga
       or:  python test_ga.py
"""

import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

import data
import fitness
import ga
import main
import report
from data import ACTIVITY_INDEX as A, ROOM_INDEX as R, TIME_INDEX as T, FACILITATOR_INDEX as F


# ------------------------------------------------------------------ helpers
def base_schedule():
    """A schedule where every activity has its own (room, time) pair and its
    own facilitator-per-slot, so tests can change one thing at a time."""
    genes = []
    for i in range(data.N_ACTIVITIES):
        genes.append([i % data.N_ROOMS, i % data.N_TIMES, i % data.N_FACILITATORS])
    return np.array(genes)


def set_gene(s, activity, room=None, time=None, fac=None):
    i = A[activity]
    if room is not None:
        s[i, data.ROOM] = R[room]
    if time is not None:
        s[i, data.TIME] = T[time]
    if fac is not None:
        s[i, data.FAC] = F[fac]
    return s


def breakdown(s, extras=False):
    return fitness.score_breakdown(s, extras)


# ----------------------------------------------------------------- the data
class TestData(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(data.ACTIVITIES), 11)
        self.assertEqual(len(data.ROOMS), 9)
        self.assertEqual(len(data.TIMES), 6)
        self.assertEqual(len(data.FACILITATORS), 10)

    def test_enrollments(self):
        expected = {"SLA101A": 40, "SLA101B": 35, "SLA191A": 45, "SLA191B": 40,
                    "SLA201": 60, "SLA291": 50, "SLA303": 25, "SLA304": 20,
                    "SLA394": 15, "SLA449": 30, "SLA451": 90}
        self.assertEqual({a.name: a.enrollment for a in data.ACTIVITIES}, expected)

    def test_listed_facilitators_exist(self):
        for a in data.ACTIVITIES:
            for f in a.preferred + a.other:
                self.assertIn(f, data.FACILITATORS, a.name)

    def test_far_buildings(self):
        self.assertTrue(data.in_far_building(R["Roman 201"]))
        self.assertTrue(data.in_far_building(R["Beach 301"]))
        self.assertFalse(data.in_far_building(R["Loft 310"]))


# -------------------------------------------------------- fitness: tables
class TestRoomSize(unittest.TestCase):
    def check(self, act, room, expected):
        self.assertAlmostEqual(fitness.room_size_score(A[act], R[room]), expected,
                               msg=f"{act} in {room}")

    def test_too_small(self):
        self.check("SLA101A", "Beach 201", -0.5)     # 18 < 40
        self.check("SLA451", "Loft 206", -0.5)       # 55 < 90

    def test_exact_fit_is_good(self):
        self.check("SLA101A", "Roman 201", 0.3)      # 40 == 40

    def test_up_to_1_5x_is_good(self):
        self.check("SLA101A", "Loft 206", 0.3)       # 55 <= 60

    def test_over_1_5x(self):
        self.check("SLA101A", "Roman 216", -0.2)     # 80 > 60, <= 120
        self.check("SLA101A", "James 325", -0.2)     # 110 <= 120

    def test_over_3x(self):
        self.check("SLA394", "James 325", -0.4)      # 110 > 45
        self.check("SLA394", "Loft 206", -0.4)       # 55 > 45


class TestFacilitatorPreference(unittest.TestCase):
    def test_preferred(self):
        self.assertEqual(fitness.facilitator_score(A["SLA101A"], F["Glen"]), 0.5)

    def test_other(self):
        self.assertEqual(fitness.facilitator_score(A["SLA101A"], F["Numen"]), 0.2)

    def test_unlisted(self):
        self.assertEqual(fitness.facilitator_score(A["SLA101A"], F["Tyler"]), -0.1)

    def test_sla449_zeldin_counts_as_preferred(self):
        self.assertEqual(fitness.facilitator_score(A["SLA449"], F["Zeldin"]), 0.5)


# ----------------------------------------------- fitness: whole schedules
class TestScheduleRules(unittest.TestCase):
    def test_base_schedule_has_no_conflicts(self):
        b = breakdown(base_schedule())
        self.assertEqual(b["room_conflict"], 0)
        self.assertAlmostEqual(b["facilitator_slot_load"], 0.2 * 11)

    def test_room_conflict_penalises_both_activities(self):
        s = base_schedule()
        set_gene(s, "SLA303", room="Loft 310", time="1 PM")
        set_gene(s, "SLA304", room="Loft 310", time="1 PM")
        self.assertAlmostEqual(breakdown(s)["room_conflict"], -1.0)

    def test_same_room_different_time_is_fine(self):
        s = base_schedule()
        set_gene(s, "SLA303", room="Loft 310", time="1 PM")
        set_gene(s, "SLA304", room="Loft 310", time="3 PM")
        self.assertEqual(breakdown(s)["room_conflict"], 0)

    def test_facilitator_double_booked(self):
        s = base_schedule()
        set_gene(s, "SLA303", time="1 PM", fac="Glen")
        set_gene(s, "SLA304", time="1 PM", fac="Glen")
        # 9 activities alone in their slot (+0.2) and 2 double booked (-0.2)
        self.assertAlmostEqual(breakdown(s)["facilitator_slot_load"], 9 * 0.2 - 2 * 0.2)

    def _load_schedule(self, assignments):
        """Assign facilitators by activity order; everything else from base."""
        s = base_schedule()
        for i, f in enumerate(assignments):
            s[i, data.FAC] = F[f]
        return s

    def test_overload_more_than_4(self):
        # Lock x5, Glen x3, Banks x3
        s = self._load_schedule(["Lock"] * 5 + ["Glen"] * 3 + ["Banks"] * 3)
        self.assertAlmostEqual(breakdown(s)["facilitator_total_load"], 5 * -0.5)

    def test_four_is_not_overload(self):
        s = self._load_schedule(["Lock"] * 4 + ["Glen"] * 4 + ["Banks"] * 3)
        self.assertEqual(breakdown(s)["facilitator_total_load"], 0)

    def test_underload_fewer_than_3(self):
        s = self._load_schedule(["Lock"] * 4 + ["Glen"] * 4 + ["Banks"] * 2 + ["Shaw"])
        # Banks (2 activities) and Shaw (1 activity): -0.4 per activity
        self.assertAlmostEqual(breakdown(s)["facilitator_total_load"], 3 * -0.4)

    def test_tyler_exempt_with_one_activity(self):
        s = self._load_schedule(["Lock"] * 4 + ["Glen"] * 3 + ["Banks"] * 3 + ["Tyler"])
        self.assertEqual(breakdown(s)["facilitator_total_load"], 0)

    def test_tyler_not_exempt_with_two_activities(self):
        s = self._load_schedule(["Lock"] * 3 + ["Glen"] * 3 + ["Banks"] * 3 + ["Tyler"] * 2)
        self.assertAlmostEqual(breakdown(s)["facilitator_total_load"], 2 * -0.4)

    def test_facilitator_consecutive_far_building(self):
        s = base_schedule()
        # (base schedule already has Zeldin on SLA449 at 1 PM - not adjacent)
        set_gene(s, "SLA303", room="Roman 201", time="10 AM", fac="Zeldin")
        set_gene(s, "SLA304", room="Loft 310", time="11 AM", fac="Zeldin")
        b = breakdown(s)
        self.assertAlmostEqual(b["facilitator_consecutive"], -0.4)
        set_gene(s, "SLA304", room="Beach 301")  # both far now: no penalty
        self.assertEqual(breakdown(s)["facilitator_consecutive"], 0)


class TestSlaRules(unittest.TestCase):
    def schedule(self, t101a, t101b, t191a, t191b, rooms=None):
        s = base_schedule()
        rooms = rooms or ("Loft 310", "Loft 206", "Frank 119", "Slater 003")
        for act, t, r in zip(("SLA101A", "SLA101B", "SLA191A", "SLA191B"),
                             (t101a, t101b, t191a, t191b), rooms):
            set_gene(s, act, room=r, time=t)
        return s

    def test_sections_far_apart(self):
        b = breakdown(self.schedule("10 AM", "3 PM", "10 AM", "3 PM"))
        self.assertAlmostEqual(b["sla_sections"], 0.5 + 0.5)

    def test_sections_same_slot(self):
        b = breakdown(self.schedule("10 AM", "10 AM", "1 PM", "1 PM"))
        self.assertAlmostEqual(b["sla_sections"], -0.5 - 0.5)

    def test_sections_four_hours_is_not_enough(self):
        b = breakdown(self.schedule("10 AM", "2 PM", "11 AM", "3 PM"))
        self.assertEqual(b["sla_sections"], 0)

    def test_101_191_consecutive(self):
        # pairs: 101A-191A gap1, 101A-191B gap4, 101B-191A gap4, 101B-191B gap1
        b = breakdown(self.schedule("10 AM", "3 PM", "11 AM", "2 PM"))
        self.assertAlmostEqual(b["sla_101_191"], 0.5 + 0.5)

    def test_101_191_consecutive_far_building_penalty(self):
        rooms = ("Roman 201", "Loft 206", "Frank 119", "Slater 003")
        b = breakdown(self.schedule("10 AM", "3 PM", "11 AM", "2 PM", rooms))
        self.assertAlmostEqual(b["sla_101_191"], (0.5 - 0.4) + 0.5)

    def test_101_191_one_hour_gap(self):
        # 101A-191A gap2, 101A-191B gap5, 101B-191A gap3, 101B-191B gap0
        b = breakdown(self.schedule("10 AM", "3 PM", "12 PM", "3 PM"))
        self.assertAlmostEqual(b["sla_101_191"], 0.25 - 0.25)

    def test_101_191_same_slot(self):
        b = breakdown(self.schedule("10 AM", "3 PM", "10 AM", "3 PM"))
        # 101A-191A gap0, 101B-191B gap0, others gap5
        self.assertAlmostEqual(b["sla_101_191"], -0.25 - 0.25)


class TestEvaluate(unittest.TestCase):
    def test_total_is_sum_of_breakdown(self):
        rng = ga.make_rng(1)
        for _ in range(20):
            s = ga.random_schedule(rng)
            self.assertAlmostEqual(fitness.evaluate(s), sum(breakdown(s).values()))

    def test_accepts_list_or_array(self):
        s = base_schedule()
        self.assertAlmostEqual(fitness.evaluate(s), fitness.evaluate(s.tolist()))

    def test_extras_only_change_when_enabled(self):
        s = base_schedule()
        b = breakdown(s)
        self.assertEqual(b["equipment"], 0)
        self.assertEqual(b["time_preference"], 0)

    def test_equipment_rule(self):
        e = fitness.equipment_score
        self.assertEqual(e(A["SLA451"], R["Frank 119"]), 0.2)    # lab + projector
        self.assertEqual(e(A["SLA451"], R["Loft 310"]), -0.1)    # lab only
        self.assertEqual(e(A["SLA451"], R["Loft 206"]), -0.3)    # none
        self.assertEqual(e(A["SLA101A"], R["Loft 206"]), 0.0)    # no requirement

    def test_time_preference_rule(self):
        p = fitness.time_preference_score
        self.assertEqual(p(F["Glen"], T["10 AM"]), 0.1)
        self.assertEqual(p(F["Glen"], T["3 PM"]), -0.2)
        self.assertEqual(p(F["Singer"], T["12 PM"]), -0.3)
        self.assertEqual(p(F["Lock"], T["12 PM"]), 0.0)

    def test_scaled_room_size(self):
        sc = fitness.scaled_room_size_score
        self.assertEqual(sc(A["SLA101A"], R["Beach 201"]), -1.0)   # too small
        self.assertEqual(sc(A["SLA101A"], R["Roman 201"]), 0.8)    # 100%
        self.assertEqual(sc(A["SLA394"], R["James 325"]), -0.6)    # 14%

    def test_violations_counts(self):
        s = base_schedule()
        set_gene(s, "SLA303", room="Loft 310", time="1 PM", fac="Glen")
        set_gene(s, "SLA304", room="Loft 310", time="1 PM", fac="Glen")
        v = fitness.violations(s)
        self.assertEqual(v["room_conflicts"], 1)
        self.assertEqual(v["facilitator_double_booked"], 1)


# ------------------------------------------------------------ GA operators
class TestOperators(unittest.TestCase):
    def setUp(self):
        self.rng = ga.make_rng(123)

    def test_random_schedule_within_domain(self):
        pop = ga.random_population(self.rng, 300)
        self.assertEqual(pop.shape, (300, 11, 3))
        for k, size in enumerate(data.DOMAIN_SIZES):
            self.assertTrue((pop[:, :, k] >= 0).all())
            self.assertTrue((pop[:, :, k] < size).all())

    def test_softmax(self):
        p = ga.softmax(np.array([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(p.sum(), 1.0)
        self.assertTrue(p[0] < p[1] < p[2])

    def test_softmax_is_stable(self):
        p = ga.softmax(np.array([1000.0, 999.0, -1000.0]))
        self.assertTrue(np.isfinite(p).all())
        self.assertAlmostEqual(p.sum(), 1.0)

    def test_crossover_takes_genes_from_parents_and_leaves_parents_alone(self):
        for method in ("uniform", "single"):
            p1, p2 = ga.random_schedule(self.rng), ga.random_schedule(self.rng)
            c1_, c2_ = p1.copy(), p2.copy()
            c1, c2 = ga.crossover(p1, p2, self.rng, method)
            np.testing.assert_array_equal(p1, c1_)
            np.testing.assert_array_equal(p2, c2_)
            for i in range(data.N_ACTIVITIES):
                self.assertTrue((c1[i] == p1[i]).all() or (c1[i] == p2[i]).all())
                # the two children are complementary
                other = p2[i] if (c1[i] == p1[i]).all() else p1[i]
                np.testing.assert_array_equal(c2[i], other)

    def test_mutation_rate_zero_changes_nothing(self):
        pop = ga.random_population(self.rng, 50)
        before = pop.copy()
        ga.mutate(pop, 0.0, self.rng)
        np.testing.assert_array_equal(pop, before)

    def test_mutation_stays_in_domain_and_rate_is_respected(self):
        pop = ga.random_population(self.rng, 2000)
        before = pop.copy()
        ga.mutate(pop, 0.5, self.rng)
        for k, size in enumerate(data.DOMAIN_SIZES):
            self.assertTrue((pop[:, :, k] < size).all())
        changed = (pop != before).mean()
        # a replacement can pick the same value, so expect a bit under 0.5
        self.assertGreater(changed, 0.35)
        self.assertLess(changed, 0.5)

    def test_next_generation_does_not_modify_parents(self):
        cfg = ga.GAConfig(population_size=40, elite=2)
        pop = ga.random_population(self.rng, 40)
        fit = ga.evaluate_population(pop)
        before = pop.copy()
        nxt = ga.next_generation(pop, fit, cfg, self.rng)
        np.testing.assert_array_equal(pop, before)
        self.assertEqual(nxt.shape, pop.shape)
        # elites survive unchanged
        np.testing.assert_array_equal(nxt[1], pop[np.argmax(fit)])

    def test_improvement_pct(self):
        self.assertAlmostEqual(ga.improvement_pct(-10.0, -5.0), 50.0)
        self.assertAlmostEqual(ga.improvement_pct(4.0, 5.0), 25.0)
        self.assertLess(ga.improvement_pct(5.0, 4.0), 0)


# ------------------------------------------------------------- full GA run
class TestRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = ga.GAConfig(population_size=250, seed=7)
        cls.result = ga.run(cls.cfg)

    def test_runs_at_least_100_generations(self):
        self.assertGreaterEqual(self.result.generations, 100)

    def test_stopping_rule(self):
        last = self.result.history[-1]
        if self.result.generations < self.cfg.max_generations:
            self.assertLess(last["improvement_pct"], self.cfg.improvement_threshold)

    def test_history_has_required_metrics(self):
        for row in self.result.history:
            self.assertLessEqual(row["worst"], row["average"])
            self.assertLessEqual(row["average"], row["best"])
        self.assertIsNone(self.result.history[0]["improvement_pct"])
        self.assertIsNotNone(self.result.history[1]["improvement_pct"])

    def test_fitness_improves(self):
        first, last = self.result.history[0], self.result.history[-1]
        self.assertGreater(last["average"], first["average"])
        self.assertGreater(last["best"], first["best"])

    def test_best_never_drops_with_elitism(self):
        bests = [r["best"] for r in self.result.history]
        for a, b in zip(bests, bests[1:]):
            self.assertGreaterEqual(b, a - 1e-9)

    def test_best_fitness_matches_schedule(self):
        self.assertAlmostEqual(self.result.best_fitness,
                               fitness.evaluate(self.result.best_schedule))

    def test_reproducible_with_seed(self):
        cfg = ga.GAConfig(population_size=250, seed=7, min_generations=5, max_generations=5)
        a, b = ga.run(cfg), ga.run(cfg)
        np.testing.assert_array_equal(a.best_schedule, b.best_schedule)
        self.assertEqual([r["average"] for r in a.history], [r["average"] for r in b.history])


# ------------------------------------------------------------------ output
class TestOutput(unittest.TestCase):
    def test_format_schedule_orders_and_groups(self):
        s = base_schedule()
        text = report.format_schedule(s, "time")
        for a in data.ACTIVITIES:
            self.assertIn(a.name, text)
        self.assertEqual(len(report.format_schedule(s, "time", limit=6).splitlines()), 2 + 6)
        by_building = report.format_schedule(s, "time", group="building")
        self.assertIn("== Roman", by_building)
        by_fac = report.format_schedule(s, "activity", group="facilitator")
        self.assertIn("== Lock", by_fac)

    def test_end_to_end_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                result = main.main(["--population", "250", "--seed", "3",
                                    "--output", tmp, "--no-plot", "--every", "50"])
            out = buf.getvalue()
            self.assertIn("Best fitness found", out)
            for name in ("schedule.txt", "fitness_history.csv", "generation_log.txt"):
                self.assertTrue(os.path.exists(os.path.join(tmp, name)), name)

            with open(os.path.join(tmp, "schedule.txt"), encoding="utf-8") as fh:
                sched = fh.read()
            self.assertIn(f"Best fitness: {result.best_fitness:.3f}", sched)
            for a in data.ACTIVITIES:
                self.assertIn(a.name, sched)

            with open(os.path.join(tmp, "fitness_history.csv"), encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), result.generations)

            with open(os.path.join(tmp, "generation_log.txt"), encoding="utf-8") as fh:
                self.assertEqual(len(fh.readlines()), result.generations)

    def test_population_minimum_enforced(self):
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()), \
                open(os.devnull, "w") as devnull:
            import sys
            old = sys.stderr
            sys.stderr = devnull
            try:
                main.parse_args(["--population", "100"])
            finally:
                sys.stderr = old


if __name__ == "__main__":
    unittest.main(verbosity=2)
