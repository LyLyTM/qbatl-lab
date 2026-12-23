"""8 benchmark tables for qbatl-lab. Run: python3 -m benchmarks.bench"""
import random
import time
from fractions import Fraction as F

from qbatl.core import (
    disparity, disparity_frontier, guarantee_prob, induced_disparity,
    lending_game, max_disparity, min_worst_disparity, mixed_value,
    random_game, repeated_bias_game, stage_matrix, symmetric_game,
)


def table1():
    print("== 1. Lending game: bias in kernel vs bias from conditioning ==")
    for bias in (F(0), F(1, 10), F(1, 5), F(3, 10)):
        g = lending_game(bias)
        ind, g0, g1 = induced_disparity(g, {0})
        print(f"bias={float(bias):.1f} induced={ind} guarantees=({g0},{g1}) "
              f"max_disparity={max_disparity(g, {0})} "
              f"min_worst={min_worst_disparity(g, {0})[0]}")


def table2():
    print("\n== 2. Pareto frontier (worst-state guarantee, worst disparity) ==")
    for name, g, blind in [
            ("symmetric, opponent aware", symmetric_game(), ()),
            ("symmetric, opponent blind", symmetric_game(), {1}),
            ("bias 1/5, opponent aware", lending_game(F(1, 5)), ()),
            ("bias 1/5, opponent blind", lending_game(F(1, 5)), {1})]:
        frontier, _ = disparity_frontier(g, {0}, blind_agents=blind)
        print(f"{name}: {[(str(a), str(b)) for a, b in frontier]}")


def table3():
    print("\n== 3. Census 60 random 2x2 games: induced vs min-worst ==")
    rng = random.Random(1)
    signs = {1: 0, -1: 0, 0: 0}
    gaps, blind_pos, shrink = [], 0, 0
    for _ in range(60):
        g = random_game(rng)
        ind = induced_disparity(g, {0})[0]
        mw = min_worst_disparity(g, {0})[0]
        signs[(ind > mw) - (ind < mw)] += 1
        gaps.append(ind - mw)
        if induced_disparity(g, {0}, blind_agents={0})[0] > 0:
            blind_pos += 1
        if induced_disparity(g, {0, 1})[0] < ind:
            shrink += 1
    print(f"induced>minworst {signs[1]}, < {signs[-1]}, = {signs[0]}; "
          f"mean gap {float(sum(gaps)/len(gaps)):.4f}")
    print(f"blind coalition still induces >0 in {blind_pos}/60 "
          f"(kernel bias); grand coalition shrinks induced in {shrink}/60")


def table4():
    print("\n== 4. Who can prevent: mean min-worst disparity by coalition ==")
    rng = random.Random(4)
    a, b, ab = [], [], []
    for _ in range(40):
        g = random_game(rng)
        a.append(min_worst_disparity(g, {0})[0])
        b.append(min_worst_disparity(g, {1})[0])
        ab.append(min_worst_disparity(g, {0, 1})[0])
    for name, xs in (("{officer}", a), ("{environment}", b), ("{both}", ab)):
        print(f"{name}: mean {float(sum(xs)/len(xs)):.4f} max {max(xs)}")


def table5():
    print("\n== 5. Repeated small bias compounds over horizon (eps=1/10) ==")
    for horizon in (1, 2, 3, 5, 10, 20):
        g = repeated_bias_game(F(1, 10), horizon)
        d, _ = disparity(g, (("go",) * 4, ("go",) * 4))
        print(f"H={horizon:2d} disparity={float(d):.4f} "
              f"closed form 1-(9/10)^H matches: {d == 1 - F(9, 10) ** horizon}")


def table6():
    print("\n== 6. Mixed vs pure guarantee (one-step, 40 games x 2 states) ==")
    rng = random.Random(2)
    diffs = []
    for _ in range(40):
        g = random_game(rng)
        for s in ("s0", "s1"):
            diffs.append(mixed_value(stage_matrix(g, s))
                         - guarantee_prob(g, {0}, s))
    print(f"mixed-pure: max {max(diffs)}, mean "
          f"{float(sum(diffs)/len(diffs)):.4f}, positive "
          f"{sum(d > 0 for d in diffs)}/{len(diffs)}")
    rng = random.Random(6)
    d = []
    for _ in range(60):
        g = random_game(rng)
        md = abs(mixed_value(stage_matrix(g, "s0"))
                 - mixed_value(stage_matrix(g, "s1")))
        d.append(md - induced_disparity(g, {0})[0])
    print(f"mixed induced - pure induced: mean {float(sum(d)/len(d)):.4f}, "
          f"pos {sum(x > 0 for x in d)}, neg {sum(x < 0 for x in d)} /60")


def table7():
    print("\n== 7. Restricted admissible strategy sets (lending, bias 1/5) ==")
    g = lending_game(F(1, 5))
    sets = {
        "unrestricted": None,
        "blind policies only": {0: [("approve",) * 4, ("reject",) * 4]},
        "approve s0 only": {0: [("approve", "reject", "approve", "approve")]},
        "reject all only": {0: [("reject",) * 4]},
    }
    for name, adm in sets.items():
        ind, g0, g1 = induced_disparity(g, {0}, admissible=adm)
        print(f"{name}: induced={ind} guarantees=({g0},{g1}) "
              f"min_worst={min_worst_disparity(g, {0}, admissible=adm)[0]}")


def table8():
    print("\n== 8. Census 30 random 3x2 games + levelling-down check ==")
    rng = random.Random(5)
    signs = {1: 0, -1: 0, 0: 0}
    for _ in range(30):
        g = random_game(rng, n_actions=(3, 2))
        ind = induced_disparity(g, {0})[0]
        mw = min_worst_disparity(g, {0})[0]
        signs[(ind > mw) - (ind < mw)] += 1
    print(f"3x2: induced>minworst {signs[1]}, < {signs[-1]}, = {signs[0]}")
    rng = random.Random(3)
    zero = sum(1 for _ in range(60)
               if min_worst_disparity(random_game(rng), {0})[0] == 0)
    print(f"random games where min-worst disparity is exactly 0: {zero}/60 "
          f"(levelling down is a structured-game phenomenon, not generic)")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (table1, table2, table3, table4, table5, table6, table7, table8):
        fn()
    print(f"\nTotal: {time.time() - t0:.1f}s")
