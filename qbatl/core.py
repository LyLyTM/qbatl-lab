"""Exact degree-of-bias measures for small concurrent stochastic games.

Lab model (self-defined; only the abstract of arXiv:2612.36864 was read):
- Finite horizon H, n agents choosing actions simultaneously each round.
- States include a sensitive pair (s0, s1) differing only in a protected
  attribute; transitions are exact Fraction distributions, terminal payoff
  of a state is the probability of the good outcome.
- A pure strategy of an agent maps every state to an action (memoryless).
  A strategy is *attribute-blind* if it plays the same action in s0 and s1.
- Measures, all exact Fractions:
  * fixed-profile disparity  |V^sigma(s0) - V^sigma(s1)|
  * coalition guarantee      g_C(s) = max_{sigma_C} min_{sigma_-C} V(s),
    induced disparity |g_C(s0) - g_C(s1)|
  * smallest worst-case disparity a coalition can guarantee:
    min_{sigma_C} max_{sigma_-C} |V(s0) - V(s1)|
  * restricted variants where the coalition may only use a finite
    admissible set of strategies.
- One-step games also support exact mixed-strategy values by support
  enumeration (solving the indifference linear systems over Fractions).
"""
from fractions import Fraction
from itertools import product
import random

F = Fraction


class Game:
    def __init__(self, states, actions, trans, payoff, horizon, pair):
        """actions: list per agent of action labels (same in every state).
        trans: dict (state, joint_action_tuple) -> dict state->Fraction.
        payoff: dict state->Fraction. pair: (s0, s1)."""
        self.states = list(states)
        self.actions = [list(a) for a in actions]
        self.trans = trans
        self.payoff = payoff
        self.horizon = horizon
        self.pair = pair
        self.n = len(actions)
        for (s, ja), dist in trans.items():
            assert sum(dist.values()) == 1, (s, ja)
            assert all(p >= 0 for p in dist.values())

    def joint_actions(self):
        return product(*self.actions)


def all_strategies(game, agent, blind=False):
    """All pure memoryless strategies of one agent: tuple action per state."""
    acts = game.actions[agent]
    s0, s1 = game.pair
    i0, i1 = game.states.index(s0), game.states.index(s1)
    out = []
    for combo in product(acts, repeat=len(game.states)):
        if blind and combo[i0] != combo[i1]:
            continue
        out.append(combo)
    return out


def eval_profile(game, profile):
    """profile: tuple of per-agent strategies. Returns dict state->value."""
    values = dict(game.payoff)
    for _ in range(game.horizon):
        new = {}
        for si, s in enumerate(game.states):
            ja = tuple(profile[a][si] for a in range(game.n))
            dist = game.trans[(s, ja)]
            new[s] = sum(p * values[t] for t, p in dist.items())
        values = new
    return values


def disparity(game, profile):
    v = eval_profile(game, profile)
    s0, s1 = game.pair
    return abs(v[s0] - v[s1]), v


def _split(game, coalition):
    coal = [a for a in range(game.n) if a in coalition]
    opp = [a for a in range(game.n) if a not in coalition]
    return coal, opp


def _profiles(game, agents, blind_agents=(), admissible=None):
    """Yield dict agent->strategy for the given agents."""
    if not agents:
        yield {}
        return
    lists = []
    for a in agents:
        if admissible is not None and a in admissible:
            lists.append(list(admissible[a]))
        else:
            lists.append(all_strategies(game, a, blind=a in blind_agents))
    for combo in product(*lists):
        yield dict(zip(agents, combo))


def _merge(game, d1, d2):
    return tuple(d1[a] if a in d1 else d2[a] for a in range(game.n))


def guarantee_prob(game, coalition, state, blind_agents=(), admissible=None):
    """max_{sigma_C} min_{sigma_-C} V(state), pure strategies, exact."""
    coal, opp = _split(game, coalition)
    best = None
    for dc in _profiles(game, coal, blind_agents, admissible):
        worst = None
        for do in _profiles(game, opp, blind_agents):
            v = eval_profile(game, _merge(game, dc, do))[state]
            if worst is None or v < worst:
                worst = v
        if best is None or worst > best:
            best = worst
    return best


def induced_disparity(game, coalition, blind_agents=(), admissible=None):
    s0, s1 = game.pair
    g0 = guarantee_prob(game, coalition, s0, blind_agents, admissible)
    g1 = guarantee_prob(game, coalition, s1, blind_agents, admissible)
    return abs(g0 - g1), g0, g1


def min_worst_disparity(game, coalition, blind_agents=(), admissible=None):
    """min_{sigma_C} max_{sigma_-C} disparity, exact; returns (value, strat)."""
    coal, opp = _split(game, coalition)
    best, best_dc = None, None
    for dc in _profiles(game, coal, blind_agents, admissible):
        worst = None
        for do in _profiles(game, opp, blind_agents):
            d, _ = disparity(game, _merge(game, dc, do))
            if worst is None or d > worst:
                worst = d
        if best is None or worst < best:
            best, best_dc = worst, dc
    return best, best_dc


def max_disparity(game, coalition, blind_agents=()):
    """Largest disparity coalition+opponents together can realise
    (opponent cooperates): max over all profiles with coalition free."""
    best = None
    for dc in _profiles(game, list(range(game.n)), blind_agents):
        prof = tuple(dc[a] for a in range(game.n))
        d, _ = disparity(game, prof)
        if best is None or d > best:
            best = d
    return best


# ---- exact mixed value of a one-step zero-sum stage game (support enum) ----

def _solve_linear(rows, rhs):
    """Solve square Fraction system; return list or None if singular."""
    n = len(rhs)
    aug = [list(rows[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def mixed_value(matrix):
    """Value of zero-sum game, row maximises. Exact, support enumeration."""
    m, n = len(matrix), len(matrix[0])
    # pure saddle first
    rowmin = [min(r) for r in matrix]
    colmax = [max(matrix[i][j] for i in range(m)) for j in range(n)]
    if max(rowmin) == min(colmax):
        return max(rowmin)
    from itertools import combinations
    for k in range(2, min(m, n) + 1):
        for rows_sup in combinations(range(m), k):
            for cols_sup in combinations(range(n), k):
                # row mix x on rows_sup makes columns in cols_sup indifferent
                eqs, rhs = [], []
                for j in cols_sup[1:]:
                    eqs.append([matrix[i][j] - matrix[i][cols_sup[0]]
                                for i in rows_sup])
                    rhs.append(F(0))
                eqs.append([F(1)] * k)
                rhs.append(F(1))
                x = _solve_linear(eqs, rhs)
                if x is None or any(v < 0 for v in x):
                    continue
                # column mix y on cols_sup makes rows in rows_sup indifferent
                eqs, rhs = [], []
                for i in rows_sup[1:]:
                    eqs.append([matrix[i][j] - matrix[rows_sup[0]][j]
                                for j in cols_sup])
                    rhs.append(F(0))
                eqs.append([F(1)] * k)
                rhs.append(F(1))
                y = _solve_linear(eqs, rhs)
                if y is None or any(v < 0 for v in y):
                    continue
                v = sum(x[t] * matrix[rows_sup[t]][cols_sup[0]]
                        for t in range(k))
                # verify optimality against all rows/columns
                if all(sum(x[t] * matrix[rows_sup[t]][j] for t in range(k)) >= v
                       for j in range(n)) and \
                   all(sum(matrix[i][cols_sup[t]] * y[t] for t in range(k)) <= v
                       for i in range(m)):
                    return v
    raise AssertionError("no equilibrium support found")


def stage_matrix(game, state):
    """One-step payoff matrix: agent0 rows, agent1 cols (2-agent games)."""
    assert game.n == 2 and game.horizon == 1
    mat = []
    for a0 in game.actions[0]:
        row = []
        for a1 in game.actions[1]:
            dist = game.trans[(state, (a0, a1))]
            row.append(sum(p * game.payoff[t] for t, p in dist.items()))
        mat.append(row)
    return mat


# ---- game families / generators ----

def lending_game(bias=F(1, 5), horizon=1):
    """Officer (agent0: approve/reject) + environment (agent1: strict/lenient
    audit). s0/s1 = same applicant, two protected attributes. Approval leads
    to good outcome with prob depending on audit and, if bias>0, attribute."""
    states = ["s0", "s1", "good", "bad"]
    trans = {}
    for s in states:
        for a0 in ("approve", "reject"):
            for a1 in ("strict", "lenient"):
                if s in ("good", "bad"):
                    trans[(s, (a0, a1))] = {s: F(1)}
                elif a0 == "reject":
                    trans[(s, (a0, a1))] = {"bad": F(1)}
                else:
                    p = F(4, 5) if a1 == "lenient" else F(1, 2)
                    if s == "s1":
                        p -= bias
                    trans[(s, (a0, a1))] = {"good": p, "bad": 1 - p}
    payoff = {"s0": F(0), "s1": F(0), "good": F(1), "bad": F(0)}
    return Game(states, [["approve", "reject"], ["strict", "lenient"]],
                trans, payoff, horizon, ("s0", "s1"))


def symmetric_game(horizon=1):
    """Identical kernels for s0/s1: any disparity must come from strategies
    conditioning on the attribute."""
    return lending_game(bias=F(0), horizon=horizon)


def random_game(rng, n_actions=(2, 2), horizon=1, grid=4):
    """Random 2-agent game on states s0,s1,good,bad; transition to good with
    probability k/grid chosen per (state, joint action)."""
    states = ["s0", "s1", "good", "bad"]
    actions = [[f"a{i}" for i in range(n_actions[0])],
               [f"b{j}" for j in range(n_actions[1])]]
    trans = {}
    for s in states:
        for ja in product(*actions):
            if s in ("good", "bad"):
                trans[(s, ja)] = {s: F(1)}
            else:
                p = F(rng.randrange(grid + 1), grid)
                trans[(s, ja)] = {"good": p, "bad": 1 - p}
    payoff = {"s0": F(0), "s1": F(0), "good": F(1), "bad": F(0)}
    return Game(states, actions, trans, payoff, horizon, ("s0", "s1"))


def repeated_bias_game(eps, horizon):
    """Each round both agents pick continue/stop; continuing in s1 loses eps
    probability mass to bad vs s0. Single effective decision repeated."""
    states = ["s0", "s1", "good", "bad"]
    trans = {}
    for s in states:
        for a0 in ("go", "stop"):
            for a1 in ("go", "stop"):
                if s in ("good", "bad"):
                    trans[(s, (a0, a1))] = {s: F(1)}
                elif a0 == "stop" or a1 == "stop":
                    trans[(s, (a0, a1))] = {"bad": F(1)}
                else:
                    p = F(1) if s == "s0" else 1 - eps
                    trans[(s, (a0, a1))] = {s: p, "bad": 1 - p}
    payoff = {"s0": F(1), "s1": F(1), "good": F(1), "bad": F(0)}
    return Game(states, [["go", "stop"], ["go", "stop"]],
                trans, payoff, horizon, ("s0", "s1"))


def disparity_frontier(game, coalition, blind_agents=()):
    """For each coalition strategy: (worst-state guarantee, worst-case
    disparity) over opponents. Returns Pareto-optimal points sorted by
    guarantee. Exposes 'levelling down': disparity 0 by guaranteeing 0."""
    coal, opp = _split(game, coalition)
    s0, s1 = game.pair
    pts = []
    for dc in _profiles(game, coal, blind_agents):
        g0 = g1 = None
        worst_d = None
        for do in _profiles(game, opp, blind_agents):
            v = eval_profile(game, _merge(game, dc, do))
            g0 = v[s0] if g0 is None else min(g0, v[s0])
            g1 = v[s1] if g1 is None else min(g1, v[s1])
            d = abs(v[s0] - v[s1])
            worst_d = d if worst_d is None else max(worst_d, d)
        pts.append((min(g0, g1), worst_d))
    pareto = []
    for p in sorted(set(pts)):
        if not any(q[0] >= p[0] and q[1] <= p[1] and q != p for q in set(pts)):
            pareto.append(p)
    return pareto, pts
