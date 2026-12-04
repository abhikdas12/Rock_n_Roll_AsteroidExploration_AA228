"""
pomcp.py: POMCPOW, an online planner over the free-flight macros. No training:
every decision builds a fresh search tree from the current belief, picks the best
first macro, and throws the tree away.

Use it like any other macro selector:
    planner = POMCPOW(grid, max_steps)
    run_macro_episode(agent, craft, asteroid, select_macro=planner, learn=False)
(`agent` only needs to hold the belief, e.g. SarsaAgent with the belief hooks.)

One decision = POMCP_SIMS simulations. Each simulation:
  1. samples a possible asteroid (latent map f) from the current belief
  2. walks down the tree, choosing macros by UCB (textbook eq. 22.3); at each history
     node a new macro is admitted only while the node has fewer than
     K_ACTION * N^ALPHA_ACTION macros (action progressive widening), so all 102 macros
     stay available but the search concentrates on promising ones
  3. simulates the chosen macro on that possible asteroid (the real FreeSpacecraft
     handlers and agent.step, with the planner's own spacecraft and random numbers)
  4. observation progressive widening: while a macro node has fewer than
     K_OBS * N^ALPHA_OBS observation branches, the new simulated observation starts a
     new branch; otherwise the simulation joins an existing branch. Each branch keeps
     the states (possible asteroids) that passed through it, weighted by how likely
     they make that branch's observation; continuing from a branch resamples one of
     them, so deeper simulations stay consistent with the observations above them
  5. at a new branch, or at the depth limit, estimates the rest of the mission from
     that branch's belief: the best of ending now, committing now (best site's expected
     landing reward minus the delta-v to reach it, if it can be reached before the
     horizon), and, with POMCP_VOI_LEAF, mapping for h more steps first and then
     committing: commit-now value + value of information of those readings (textbook
     eq. 6.9, the same math as FreeFlightETC's VOI rule) - their cost
  6. backs the return up the path (counts N, average values Q)
Branch beliefs are the Gaussian belief updated with the branch's observations (one
batched Kalman update per macro), computed only when needed.

Exploration: the UCB bonus uses c = POMCP_C * (R_SUCCESS - R_CRASH), so POMCP_C is
unitless. tune_c() compares several values on the same asteroids.
"""

import math
import time

import numpy as np

import config
from scipy.stats import norm

from agent import (Macro, MacroType, execute_macro, landing_payoffs, landing_utility, legal_macros)
from asteroid import (Asteroid, LandingResult, Observation, latent_to_quality, noise_sigma,
                      outcome_probs, sites_in_view)
from orbits import FreeSpacecraft, Mode, coast, turn_normal


# =============================================================================
# A possible asteroid, built from a sampled latent map
# =============================================================================
class Hypothesis:
    '''An asteroid-shaped object whose truth is a map sampled from the belief.
    Has what FreeSpacecraft needs: sites, D, neighbors, f, q, probs, observe, sample_outcome.'''
    observe = Asteroid.observe
    sample_outcome = Asteroid.sample_outcome

    def __init__(self, f, grid):
        self.f = f
        self.sites, self.D, self.neighbors = grid.sites, grid.D, grid.neighbors
        self.q = latent_to_quality(f)
        self.probs = outcome_probs(self.q)
        self.rng = None


class _Collector:
    '''stands in for the agent inside execute_macro: records observations, keeps no belief'''

    def __init__(self, gamma):
        self.gamma = gamma
        self.obs = []

    def observe(self, obs):
        if obs is not None:
            self.obs.append(obs)


# =============================================================================
# Tree nodes
# =============================================================================
class HistoryNode:
    '''A history ending in an observation (or the root). Holds the macros tried from it,
    the physical state after it, the particles (possible asteroids) that reached it,
    and, once computed, its belief.'''
    __slots__ = ("parent", "obs", "state", "depth", "N", "children", "order", "next_i",
                 "particles", "logw", "belief")

    def __init__(self, parent, obs, state, depth):
        self.parent, self.obs, self.state, self.depth = parent, obs, state, depth
        self.N = 0
        self.children = []         # MacroNodes
        self.order = None          # proposal order of macros (built on first visit)
        self.next_i = 0
        self.particles = []        # (state, f, reward, steps)
        self.logw = []
        self.belief = None


class MacroNode:
    __slots__ = ("macro", "N", "Q", "children")

    def __init__(self, macro):
        self.macro, self.N, self.Q = macro, 0, 0.0
        self.children = []         # HistoryNodes (observation branches)


# =============================================================================
# Planner
# =============================================================================
class POMCPOW:
    def __init__(self, grid, max_steps, n_sims=None, depth=None, c=None, seed=None,
                 time_limit=None, k_action=None, alpha_action=None, k_obs=None, alpha_obs=None,
                 voi_leaf=None, voi_steps=None, voi_samples=None, analytic_land=None):
        self.grid = grid
        self.max_steps = max_steps
        self.n_sims = config.POMCP_SIMS if n_sims is None else n_sims
        self.depth = config.POMCP_DEPTH if depth is None else depth
        self.c_unitless = config.POMCP_C if c is None else c
        self.c = self.c_unitless * (config.R_SUCCESS - config.R_CRASH)
        self.time_limit = config.POMCP_TIME_LIMIT if time_limit is None else time_limit
        self.k_a = config.POMCP_K_ACTION if k_action is None else k_action
        self.a_a = config.POMCP_ALPHA_ACTION if alpha_action is None else alpha_action
        self.k_o = config.POMCP_K_OBS if k_obs is None else k_obs
        self.a_o = config.POMCP_ALPHA_OBS if alpha_obs is None else alpha_obs
        self.voi_leaf = config.POMCP_VOI_LEAF if voi_leaf is None else voi_leaf
        self.voi_steps = tuple(config.POMCP_VOI_STEPS if voi_steps is None else voi_steps)
        self.voi_samples = config.POMCP_VOI_SAMPLES if voi_samples is None else voi_samples
        self.analytic_land = config.POMCP_ANALYTIC_LAND if analytic_land is None else analytic_land
        self.gamma = config.GAMMA
        self.rng = np.random.default_rng(seed)
        self.sim = FreeSpacecraft(grid, seed=None if seed is None else seed + 1)   # never the real spacecraft
        self.sim.rng = self.rng
        self.last = {}             # diagnostics of the last decision

    # ---- the selector interface -----------------------------------------------------
    def __call__(self, agent, s, legal):
        if len(legal) == 1:
            return legal[0]
        if agent.belief is None:
            raise ValueError("POMCPOW needs the agent to hold a belief (pass belief_init / belief_update)")
        return self.plan(agent.belief, s)

    def plan(self, belief, s):
        t0 = time.perf_counter()
        root = HistoryNode(None, None, s, 0)
        root.belief = belief
        mu = belief.mu
        L = np.linalg.cholesky(belief.Sigma + config.CHOLESKY_NONZERO * np.eye(len(mu)))
        sims = 0
        while sims < self.n_sims:
            f = mu + L @ self.rng.standard_normal(len(mu))     # a possible asteroid
            self._simulate(root, s, f, self.depth)
            sims += 1
            if self.time_limit and time.perf_counter() - t0 > self.time_limit:
                break
        tried = [m for m in root.children if m.N > 0]
        best = max(tried, key=lambda m: (m.Q, m.N))
        self.last = {"sims": sims, "seconds": time.perf_counter() - t0,
                     "macros_tried": len(tried), "best_Q": best.Q, "best_N": best.N,
                     "root": sorted(((m.Q, m.N, m.macro) for m in tried), key=lambda x: -x[0])[:5]}
        return best.macro

    # ---- one simulation ------------------------------------------------------------
    def _simulate(self, node, s, f, depth):
        if s.terminal:
            return 0.0
        if depth == 0:
            return self._leaf_value(node, s)

        mnode = self._choose_macro(node, s)
        if self.analytic_land and mnode.macro.type == MacroType.LAND_AND_SAMPLE:
            # exact expected value of landing here (with retries and dispersion) instead of
            # one sampled outcome: a sampled landing returns about +-1000, far noisier than
            # the differences between macros that the search has to resolve
            total = self._land_value(node, s)
            node.N += 1
            mnode.N += 1
            mnode.Q += (total - mnode.Q) / mnode.N
            return total
        s2, r, k, obs = self._generate(s, f, mnode.macro)

        if len(mnode.children) <= self.k_o * max(mnode.N, 1) ** self.a_o:
            child = HistoryNode(node, obs, s2, node.depth + 1)       # a new observation branch
            mnode.children.append(child)
            self._add_particle(child, s2, f, r, k)
            total = r + self.gamma ** k * (0.0 if s2.terminal else self._leaf_value(child, s2))
        else:
            counts = np.array([ch.N + 1.0 for ch in mnode.children])   # join an existing branch
            child = mnode.children[int(self.rng.choice(len(counts), p=counts / counts.sum()))]
            self._add_particle(child, s2, f, r, k)
            s3, f3, r3, k3 = self._resample(child)                    # continue from a consistent particle
            total = r3 + self.gamma ** k3 * self._simulate(child, s3, f3, depth - 1)

        node.N += 1
        mnode.N += 1
        mnode.Q += (total - mnode.Q) / mnode.N
        child.N += 1
        return total

    def _choose_macro(self, node, s):
        '''action progressive widening, then UCB (eq. 22.3) over the admitted macros'''
        if node.order is None:
            node.order = self._proposal_order(node, s)
        if node.next_i < len(node.order) and len(node.children) <= self.k_a * max(node.N, 1) ** self.a_a:
            node.children.append(MacroNode(node.order[node.next_i]))
            node.next_i += 1
        for m in node.children:
            if m.N == 0:
                return m
        logN = math.log(node.N)
        return max(node.children, key=lambda m: m.Q + self.c * math.sqrt(logN / m.N))

    def _proposal_order(self, node, s):
        '''every legal macro, sensible ones first: aim at the best site, land here, end,
        go straight, then the rest in random order (progressive widening admits them in
        this order, so the first few get searched early)'''
        legal = legal_macros(self.sim, s)
        first = []
        aim = self._aim_macro(self._belief(node), s, set(legal))
        for m in (aim, Macro(MacroType.LAND_AND_SAMPLE), Macro(MacroType.END_MISSION)):
            if m is not None and m in legal and m not in first:
                first.append(m)
        coasts = sorted(config.COAST_STEPS, reverse=True)
        for k in coasts[:2]:
            m = Macro(MacroType.TURN_COAST, 0.0, k)
            if m in legal and m not in first:
                first.append(m)
        rest = [m for m in legal if m not in first]
        self.rng.shuffle(rest)
        return first + rest

    def _aim_macro(self, belief, s, legal_set):
        '''turn toward the best reachable site under the belief, coast toward it'''
        if s.mode != Mode.ORBIT:
            return None
        U = landing_utility(belief, s.sample_value) - config.FUEL_WEIGHT * self.sim.reach_dv(s)
        target = int(np.argmax(U))
        if target == s.site:
            return Macro(MacroType.LAND_AND_SAMPLE)
        bearing, arc = self.sim.site_bearings(s)
        kmax = int(round(config.TURN_MAX_DEG / config.TURN_STEP_DEG))
        j = int(np.clip(round(np.degrees(bearing[target]) / config.TURN_STEP_DEG), -kmax, kmax))
        th = 0.0 if j == 0 else round(j * config.TURN_STEP_DEG, 9)
        steps = max(1, int(round(arc[target] / self.sim.step_rad)))
        fits = [k for k in config.COAST_STEPS if k <= steps]
        m = Macro(MacroType.TURN_COAST, th, max(fits) if fits else min(config.COAST_STEPS))
        return m if m in legal_set else None

    # ---- generative model ----------------------------------------------------------
    def _generate(self, s, f, macro):
        '''simulate macro from s on the possible asteroid f; returns (s', reward, steps, observations)'''
        self.sim.ast = Hypothesis(f, self.grid)
        col = _Collector(self.gamma)
        s2, R, _, k, _ = execute_macro(col, self.sim, s, macro, self.max_steps)
        return s2, R, k, col.obs

    # ---- particles at a branch -----------------------------------------------------
    def _add_particle(self, node, s2, f, r, k):
        node.particles.append((s2, f, r, k))
        node.logw.append(self._loglik(node, s2, f))

    def _loglik(self, node, s2, f):
        '''log P(this branch's observation | the particle): Gaussian readings under its map f,
        and the landing outcome's probability at its quality; -inf if its physical
        state differs from the branch's (a different landing outcome or touchdown site)'''
        b = node.state
        if (s2.mode != b.mode or s2.site != b.site or s2.canisters_left != b.canisters_left
                or s2.sample_value != b.sample_value or s2.crashed != b.crashed or s2.time != b.time):
            return -math.inf
        if s2.pos is not None and not np.allclose(s2.pos, b.pos, atol=1e-9):
            return -math.inf
        ll = 0.0
        for o in node.obs:
            if isinstance(o, Observation):
                d = (o.values - f[o.sites]) / o.sigmas
                ll -= 0.5 * float(d @ d)
            else:  # LandingResult
                p = outcome_probs(latent_to_quality(f[o.site]))[config.OUTCOMES.index(o.outcome)]
                ll += math.log(max(p, 1e-300))
        return ll

    def _resample(self, node):
        lw = np.array(node.logw)
        w = np.exp(lw - lw.max())
        return node.particles[int(self.rng.choice(len(w), p=w / w.sum()))]

    # ---- beliefs and leaf values ---------------------------------------------------
    def _belief(self, node):
        '''the branch's belief: its parent's belief updated with its observations
        (readings batched into one Kalman update between landings). Cached on
        internal nodes; at the depth limit it is used once, so not kept.'''
        if node.belief is not None:
            return node.belief
        b = self._belief(node.parent).copy()
        batch = []

        def flush():
            if batch:
                b.update(Observation(np.concatenate([o.sites for o in batch]),
                                     np.concatenate([o.values for o in batch]),
                                     np.concatenate([o.sigmas for o in batch]),
                                     np.concatenate([o.offsets for o in batch]), "latent"))
                batch.clear()
        for o in node.obs:
            if isinstance(o, LandingResult):
                flush()
                b.update(o)
            else:
                batch.append(o)
        flush()
        if node.depth < self.depth:
            node.belief = b
        return b

    def _leaf_value(self, node, s):
        '''value of the rest of the mission, estimated from the branch's belief: the best of
        ending now, committing now (land once at the best site reachable before the horizon,
        net of the delta-v to aim at it and land), and, with voi_leaf, mapping for h more
        steps first and then committing'''
        if s.terminal:
            return 0.0
        if s.sufficient:
            return float(config.R_SUCCESS)
        quit_now = float(config.R_FAIL)
        usable = config.DV_BUDGET - config.RETURN_RESERVE - s.dv_used
        if s.canisters_left == 0 or s.mode != Mode.ORBIT or usable < config.LAND_DV + config.TAKEOFF_DV:
            return quit_now
        belief = self._belief(node)
        reach = self.sim.reach_dv(s)
        _, arc = self.sim.site_bearings(s)
        steps_needed = arc / self.sim.step_rad + 2                 # coast there, land, take off
        time_left = self.max_steps - s.time
        affordable = reach + config.LAND_DV + config.TAKEOFF_DV <= usable
        ok = (steps_needed <= time_left) & affordable
        if not ok.any():
            return quit_now
        fuel = config.FUEL_WEIGHT * (reach + config.LAND_DV)
        values = self._site_values(belief.mu, belief.var(), belief, s) - fuel
        commit_now = float(values[ok].max())
        best = max(quit_now, commit_now)
        if self.voi_leaf:
            best = max(best, commit_now + self._voi_gain(belief, s, fuel, steps_needed,
                                                         time_left, affordable, commit_now))
        return best

    def _land_value(self, node, s):
        '''expected rest-of-mission value of LAND_AND_SAMPLE on the site below, from the
        node's belief: land, retry the same site after a partial sample, with dispersion'''
        b = self._belief(node)
        v = self._site_values(b.mu, b.var(), b, s)[s.site]
        return float(v - config.FUEL_WEIGHT * config.LAND_DV)

    # ---- value of information at a leaf -------------------------------------------
    def _site_values(self, mu, var, belief, s):
        '''expected end-of-mission reward of committing to each site: land there, and land
        again at the same site after a partial sample while canisters remain (what a
        simulated LAND_AND_SAMPLE can do), including landing dispersion onto neighbors.
        Averaged over each site's quality on the belief's
        quadrature points, so a retry's outcome stays correlated with the first landing's.
        mu (..., n) and var (n,) can describe a batch of possible future beliefs.
        (landing_utility, used by the ETC, counts a mid result as failure instead.)'''
        f = mu[..., None] + np.sqrt(var)[..., None] * belief._x           # (..., n, Q)
        P = outcome_probs(100 * norm.cdf(f))                              # (..., n, Q, 3)
        g, m, b = P[..., 0], P[..., 1], P[..., 2]
        thr, R_S, R_F, R_C = (config.SAMPLE_THRESHOLD, config.R_SUCCESS,
                              config.R_FAIL, config.R_CRASH)
        retry_fuel = config.FUEL_WEIGHT * (config.LAND_DV + config.TAKEOFF_DV)

        def value(sample, canisters):
            if sample >= thr:
                return R_S
            if canisters == 0:
                return R_F
            v = b * R_C
            for prob, gained in ((g, config.SAMPLE_VALUE["good"]), (m, config.SAMPLE_VALUE["mid"])):
                after = sample + gained
                v = v + prob * (R_S if after >= thr else value(after, canisters - 1) - retry_fuel)
            return v
        v = value(s.sample_value, s.canisters_left) @ belief._w                   # (..., n) if it lands on target
        # landing dispersion: on target w.p. P_LAND_ON_TARGET, else on a random neighbor
        # (whose own value already includes retrying there, where the take-off returns)
        p = config.P_LAND_ON_TARGET
        return p * v + (1 - p) * v[..., self.grid.neighbors].mean(axis=-1)

    def _voi_gain(self, belief, s, fuel, steps_needed, time_left, affordable, commit_now):
        '''best over h in voi_steps of  E[commit value after h more steps of mapping]
        - commit-now value - the mapping's cost  (textbook eq. 6.9 minus its cost).
        The mapping path is the expert's sweep: coast, and at the end of each lap turn by
        ETC_FREE_SWEEP_DEG, so lookaheads longer than a lap reach new ground.
        Readings of the same site along the path are merged into one reading with the summed
        precision, which is exact for a Gaussian belief and keeps the solve small.'''
        gain = 0.0
        lap = config.N_TRACK_POINTS
        sweep = config.ETC_FREE_SWEEP_DEG
        for h in self.voi_steps:
            ok_h = (steps_needed + h <= time_left) & affordable
            if not ok_h.any():
                continue
            prec = np.zeros(belief.n_sites)
            n, p, turns = s.n, s.p, 0
            for j in range(1, h + 1):
                if j > 1 and (j - 1) % lap == 0:                        # end of a lap: next plane
                    n = turn_normal(n, p, np.radians(sweep))
                    turns += 1
                p = coast(n, p, self.sim.step_rad)
                idx, off = sites_in_view(self.sim.site_vecs, p, config.OBS_RADIUS)
                sig = noise_sigma(off, config.OBS_RADIUS, config.OBS_SIGMA_NADIR, config.OBS_SIGMA_EDGE)
                np.add.at(prec, idx, 1.0 / sig ** 2)
            map_cost = config.FUEL_WEIGHT * turns * self.sim.turn_dv(sweep) + config.TIME_COST * h
            v = np.flatnonzero(prec)
            Sigma, mu = belief.Sigma, belief.mu
            C = Sigma[:, v]
            S = C[v, :] + np.diag(1.0 / prec[v])
            G = np.linalg.solve(S, C.T).T                                   # Kalman gain (n, m)
            var_post = np.maximum(np.diag(Sigma) - np.einsum("ij,ij->i", G, C), 1e-12)
            innov = self.rng.standard_normal((self.voi_samples, len(v))) @ np.linalg.cholesky(S).T
            u = self._site_values(mu + innov @ G.T, var_post, belief, s) - fuel
            later = u[:, ok_h].max(axis=1).mean()
            gain = max(gain, later - commit_now - map_cost)
        return gain


# =============================================================================
# Running and tuning
# =============================================================================
def run_pomcp(grid, asteroids, max_steps, belief="correlated", seed=0, planner_kwargs=None,
              verbose=False, craft_seed=None):
    '''One greedy episode per asteroid with POMCPOW choosing every macro.
    Returns run_macro_episode's stats per asteroid.'''
    from agent import SarsaAgent, run_macro_episode
    from belief import CorrelatedBelief, IndependentBelief, update_belief
    cls = CorrelatedBelief if belief == "correlated" else IndependentBelief
    agent = SarsaAgent(seed=seed, belief_init=lambda: cls(grid), belief_update=update_belief)
    craft = FreeSpacecraft(grid, seed=seed if craft_seed is None else craft_seed)
    planner = POMCPOW(grid, max_steps, seed=seed, **(planner_kwargs or {}))
    out = []
    for i, a in enumerate(asteroids):
        t0 = time.perf_counter()
        st = run_macro_episode(agent, craft, a, select_macro=planner, max_steps=max_steps, learn=False)
        st["seconds"] = time.perf_counter() - t0
        out.append(st)
        if verbose:
            print(f"  asteroid {i}: {st['outcome']}, reward {st['total_reward']:.1f}, "
                  f"{st['decisions']} decisions, {st['seconds']:.0f}s")
    return out


def tune_c(grid, asteroids, max_steps, c_values, seed=0, n_sims=None, verbose=True):
    '''Compare exploration constants on the same asteroids with the same seeds
    (common random numbers), so differences come from c, not luck.
    Returns {c: (mean reward, standard error, success rate)}.'''
    results = {}
    for c in c_values:
        stats = run_pomcp(grid, asteroids, max_steps, seed=seed,
                          planner_kwargs={"c": c, "n_sims": n_sims})
        rewards = np.array([st["total_reward"] for st in stats])
        succ = np.mean([st["outcome"] in ("end_mission", "timeout") and st["final_state"].sufficient
                        for st in stats])
        se = rewards.std(ddof=1) / math.sqrt(len(rewards)) if len(rewards) > 1 else float("nan")
        results[c] = (float(rewards.mean()), float(se), float(succ))
        if verbose:
            print(f"c = {c:<6} mean reward {rewards.mean():8.1f} +- {se:6.1f}   success {succ:.2f}")
    return results
