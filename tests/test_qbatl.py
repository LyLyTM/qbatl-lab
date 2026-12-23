import random
import unittest
from fractions import Fraction as F

from qbatl.core import (
    Game, all_strategies, disparity, disparity_frontier, eval_profile,
    guarantee_prob, induced_disparity, lending_game, max_disparity,
    min_worst_disparity, mixed_value, random_game, repeated_bias_game,
    stage_matrix, symmetric_game,
)


class TestMeasures(unittest.TestCase):
    def test_symmetric_kernel_induced_zero(self):
        g = symmetric_game()
        self.assertEqual(induced_disparity(g, {0}), (F(0), F(1, 2), F(1, 2)))

    def test_symmetric_kernel_max_disparity_from_conditioning(self):
        # officer approves only s0, lenient audit: 4/5 vs 0
        self.assertEqual(max_disparity(symmetric_game(), {0}), F(4, 5))

    def test_bias_kernel_induced_equals_bias(self):
        for bias in (F(1, 10), F(1, 5), F(3, 10)):
            ind, g0, g1 = induced_disparity(lending_game(bias), {0})
            self.assertEqual(ind, bias)
            self.assertEqual((g0, g1), (F(1, 2), F(1, 2) - bias))

    def test_levelling_down(self):
        # reject-everyone guarantees disparity 0 and outcome 0
        g = lending_game(F(1, 5))
        self.assertEqual(min_worst_disparity(g, {0})[0], F(0))
        frontier, _ = disparity_frontier(g, {0})
        self.assertEqual(frontier[0], (F(0), F(0)))

    def test_frontier_symmetric_opponent_conditions(self):
        frontier, _ = disparity_frontier(symmetric_game(), {0})
        self.assertEqual(frontier, [(F(0), F(0)), (F(1, 2), F(3, 10))])

    def test_frontier_blind_opponent_kills_disparity(self):
        frontier, _ = disparity_frontier(symmetric_game(), {0},
                                         blind_agents={1})
        self.assertEqual(frontier, [(F(1, 2), F(0))])

    def test_frontier_blind_opponent_keeps_kernel_bias(self):
        frontier, _ = disparity_frontier(lending_game(F(1, 5)), {0},
                                         blind_agents={1})
        self.assertEqual(frontier, [(F(0), F(0)), (F(3, 10), F(1, 5))])

    def test_blind_strategies_count(self):
        g = symmetric_game()
        self.assertEqual(len(all_strategies(g, 0)), 16)
        self.assertEqual(len(all_strategies(g, 0, blind=True)), 8)

    def test_restricted_admissible(self):
        g = lending_game(F(1, 5))
        adm = {0: [("approve",) * 4, ("reject",) * 4]}
        self.assertEqual(induced_disparity(g, {0}, admissible=adm)[0], F(1, 5))
        adm2 = {0: [("approve", "reject", "approve", "approve")]}
        self.assertEqual(induced_disparity(g, {0}, admissible=adm2),
                         (F(1, 2), F(1, 2), F(0)))

    def test_grand_coalition_guarantee_is_best_case(self):
        g = lending_game(F(1, 5))
        self.assertEqual(induced_disparity(g, {0, 1}),
                         (F(1, 5), F(4, 5), F(3, 5)))

    def test_environment_coalition_induces_nothing_here(self):
        # environment alone cannot guarantee any good outcome (reject blocks)
        self.assertEqual(induced_disparity(lending_game(F(1, 5)), {1})[0], F(0))

    def test_repeated_bias_closed_form(self):
        for horizon in (1, 2, 3, 5, 10):
            g = repeated_bias_game(F(1, 10), horizon)
            d, _ = disparity(g, (("go",) * 4, ("go",) * 4))
            self.assertEqual(d, 1 - F(9, 10) ** horizon)

    def test_fixed_profile_disparity(self):
        g = lending_game(F(1, 5))
        prof = (("approve",) * 4, ("lenient",) * 4)
        d, v = disparity(g, prof)
        self.assertEqual((v["s0"], v["s1"], d), (F(4, 5), F(3, 5), F(1, 5)))


class TestMixed(unittest.TestCase):
    def test_matching_pennies(self):
        mat = [[F(1), F(0)], [F(0), F(1)]]
        self.assertEqual(mixed_value(mat), F(1, 2))

    def test_pure_saddle(self):
        mat = [[F(3, 4), F(1, 2)], [F(1, 4), F(0)]]
        self.assertEqual(mixed_value(mat), F(1, 2))

    def test_mixed_at_least_pure_guarantee_census(self):
        rng = random.Random(7)
        for _ in range(25):
            g = random_game(rng)
            for s in ("s0", "s1"):
                self.assertGreaterEqual(mixed_value(stage_matrix(g, s)),
                                        guarantee_prob(g, {0}, s))


class TestCensusInvariants(unittest.TestCase):
    def test_induced_vs_minworst_no_fixed_order(self):
        rng = random.Random(1)
        signs = set()
        for _ in range(40):
            g = random_game(rng)
            ind = induced_disparity(g, {0})[0]
            mw = min_worst_disparity(g, {0})[0]
            signs.add((ind > mw) - (ind < mw))
        self.assertEqual(signs, {-1, 0, 1})

    def test_coalition_growth_can_shrink_induced(self):
        rng = random.Random(1)
        shrinks = 0
        for _ in range(40):
            g = random_game(rng)
            if induced_disparity(g, {0, 1})[0] < induced_disparity(g, {0})[0]:
                shrinks += 1
        self.assertGreater(shrinks, 0)

    def test_guarantee_monotone_in_coalition(self):
        rng = random.Random(11)
        for _ in range(25):
            g = random_game(rng)
            for s in ("s0", "s1"):
                self.assertLessEqual(guarantee_prob(g, {0}, s),
                                     guarantee_prob(g, {0, 1}, s))

    def test_minworst_monotone_in_coalition(self):
        rng = random.Random(13)
        for _ in range(25):
            g = random_game(rng)
            self.assertLessEqual(min_worst_disparity(g, {0, 1})[0],
                                 min_worst_disparity(g, {0})[0])

    def test_values_in_unit_interval(self):
        rng = random.Random(17)
        for _ in range(20):
            g = random_game(rng)
            for dc0 in all_strategies(g, 0)[:4]:
                v = eval_profile(g, (dc0, all_strategies(g, 1)[0]))
                for val in v.values():
                    self.assertTrue(F(0) <= val <= F(1))

    def test_transition_validation(self):
        with self.assertRaises(AssertionError):
            Game(["s0", "s1"], [["a"], ["b"]],
                 {("s0", ("a", "b")): {"s0": F(1, 2)},
                  ("s1", ("a", "b")): {"s1": F(1)}},
                 {"s0": F(0), "s1": F(0)}, 1, ("s0", "s1"))


if __name__ == "__main__":
    unittest.main()
