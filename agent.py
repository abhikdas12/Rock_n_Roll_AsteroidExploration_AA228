"""
agent.py: online SARSA for the asteroid mission, adapted from project2.py,
plus the explore-then-commit (ETC) heuristic policy.

project2.py learned offline from a CSV of (s, a, r, sp) rows. Here the agent
learns online: it acts in the environment, observes the next state, picks the
next action, and updates Q from that (s, a, r, s', a') step.

What the agent uses from orbits.Spacecraft (`craft` below):
    craft.reset(asteroid) -> State          start a new episode on this asteroid
    craft.legal_actions(s) -> list[Action]  actions allowed in state s
    craft.handlers[a.type](s, a)            one action -> (State, dv, info)
    craft.observe(s) -> Observation | None  noisy look at the sites in view (orbit only)

The episode itself lives here:
    reward()       Euclid's reward model, from (s, a, s2, dv); higher is better
    step()         dispatch one action, score it with reward(), take an observation
                   after every propagation action, and enforce the finite horizon
    run_episode()  the SARSA loop; each observation (orbit readings, or a landing
                   outcome) goes to agent.observe(), which updates agent.belief
                   through the belief_update hook

The belief lives in belief.py. Wire it in with
    SarsaAgent(belief_init=lambda: CorrelatedBelief(grid), belief_update=update_belief)
Without it the placeholders below keep agent.belief = None.

Macro-actions (free flight, for the RL agent; orbits.FreeSpacecraft):
    TURN_COAST(theta, k)  turn the velocity by theta (0 = straight on), then coast k steps
    LAND_AND_SAMPLE       land on the site below; if still on the surface, take off again
    END_MISSION           return home
    legal_macros() lists them, execute_macro() runs one through step(), and
    run_macro_episode() runs semi-Markov SARSA over them (target R + gamma^k Q(s', m')),
    with optional belief-based potential shaping (BeliefShaping). Who picks each macro
    is passed in as select_macro(agent, s, legal_macros): random_macro, the free-flight
    expert FreeFlightETC(craft), or qnet.dqn_select (the network).
    VOI option (config.ETC_USE_VOI / main.py --voi): FreeFlightETC can stop mapping early
    once the value of information of more readings no longer pays for its delta-v.

Action selection is passed in as select_action(agent, s, legal_actions) -> Action,
so strategies can be swapped without touching the SARSA update:
    greedy               argmax Q (placeholder)
    ExploreThenCommit    map orbit by orbit, then commit to the best site once the
                         delta-v left hits config.ETC_COMMIT_DV (or coverage is done)
"""

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

import config
from asteroid import LandingResult
from orbits import PROPAGATION_ACTIONS, Action, ActionType, Mode, State
# NEW (merged from the ETC version: the VOI commit rule) --------------------------
from scipy.stats import norm
from asteroid import noise_sigma, outcome_probs, sites_in_view
# END NEW -------------------------------------------------------------------------


# ----------------------------------------------------------------------
# Belief hooks (defaults when no belief is wired in; see belief.py)
# ----------------------------------------------------------------------
def belief_init_placeholder(grid=None):
    '''no belief: agent.belief stays None'''
    return None


def belief_update_placeholder(belief, obs):
    '''no belief: returns it unchanged'''
    return belief


class SarsaAgent:
    def __init__(self,
                 gamma=config.GAMMA,
                 alpha_init=config.ALPHA_INIT,
                 alpha_decay=config.ALPHA_DECAY,
                 representation=config.REPRESENTATION,
                 encode_state=None,
                 features=None,
                 belief_init=belief_init_placeholder,
                 belief_update=belief_update_placeholder,
                 seed=None):
        '''
        encode_state(State) -> hashable key. Used by the tabular representation.
            Default: the State itself (it's a frozen dataclass, so hashable).
            Continuous fields like fuel need binning here (config.FUEL_BIN);
            later, this is where the belief gets turned into agent input.
        features(State, Action) -> 1-D np.ndarray. Required for "poly";
            Q(s, a) = theta . features(s, a).
        belief_init() -> belief, belief_update(belief, obs) -> belief, where obs is an
            asteroid.Observation (orbit readings) or asteroid.LandingResult.
            The agent holds the belief (self.belief) because it is what the agent
            knows; policies such as ExploreThenCommit read it from here.
        '''
        if representation not in ("tabular", "poly"):
            raise ValueError(f"unknown representation {representation!r}")
        if representation == "poly" and features is None:
            raise ValueError('representation "poly" needs a features(s, a) function')

        self.gamma = gamma
        self.alpha_init = alpha_init
        self.alpha_decay = alpha_decay
        self.alpha = alpha_init
        self.representation = representation
        self.encode_state = encode_state if encode_state is not None else (lambda s: s)
        self.features = features
        self.rng = np.random.default_rng(seed)
        self.belief_init = belief_init
        self.belief_update = belief_update
        self.belief = None
        self.n_observations = 0                   # observations folded into the belief this episode

        # tabular: Q[(state_key, action)], unseen pairs default to 0 (same as project2)
        self.Q = defaultdict(float)
        # poly: weight vector, sized on the first call to features()
        self.theta = None

        # visit counts, kept for coverage (ETC) and count-based exploration (e.g. UCB1).
        # keyed by visit_key(s) = (orbit_id, track_idx), cleared every episode by reset_counts()
        self.N_s = defaultdict(int)
        self.N_sa = defaultdict(int)

    # ------------------------------------------------------------------
    # Q-function
    # ------------------------------------------------------------------
    def q(self, s, a):
        '''Q(s, a) under the current parameters'''
        if self.representation == "tabular":
            return self.Q[(self.encode_state(s), a)]
        phi = self._phi(s, a)
        return float(self.theta @ phi)

    def _phi(self, s, a):
        phi = np.asarray(self.features(s, a), dtype=float)
        if self.theta is None:
            self.theta = np.zeros_like(phi)
        return phi

    def greedy_action(self, s, legal_actions):
        '''pi(s) = argmax over legal actions of Q(s, a); ties broken at random'''
        vals = np.array([self.q(s, a) for a in legal_actions])
        best = np.flatnonzero(vals == vals.max())
        return legal_actions[int(self.rng.choice(best))]

    # ------------------------------------------------------------------
    # Belief
    # ------------------------------------------------------------------
    def reset_belief(self):
        '''start-of-episode belief (the prior); run_episode calls this'''
        self.belief = self.belief_init()
        self.n_observations = 0

    def observe(self, obs):
        '''fold one Observation / LandingResult into the belief; None is ignored'''
        if obs is None:
            return
        self.belief = self.belief_update(self.belief, obs)
        self.n_observations += 1

    # ------------------------------------------------------------------
    # Visit counts
    # ------------------------------------------------------------------
    def visit_key(self, s):
        if not isinstance(s, State):              # free flight: no catalog track points
            return ("site", s.site if s.mode == Mode.ORBIT else None)
        return self._catalog_visit_key(s)

    def _catalog_visit_key(self, s):
        '''key for the visit counts: (orbit_id, track_idx); (None, None) when LANDED / TERMINAL.
        Q stays keyed by encode_state: if Q used (orbit_id, track_idx), every LANDED
        state would collapse to (None, None) and Q couldn't tell samples apart.'''
        return (s.orbit_id, s.track_idx)

    def record_visit(self, s, a):
        k = self.visit_key(s)
        self.N_s[k] += 1
        self.N_sa[(k, a)] += 1

    def reset_counts(self):
        '''clears N_s / N_sa. ExploreThenCommit.reset(agent) calls this before every
        episode, so coverage starts at zero on each new asteroid. If UCB later needs
        counts across episodes, give it a separate counter.'''
        self.N_s.clear()
        self.N_sa.clear()

    # ------------------------------------------------------------------
    # SARSA update
    # ------------------------------------------------------------------
    def update(self, s, a, r, s2, a2, terminal, discount=None):
        '''one SARSA step. r is a reward (higher is better).
        terminal=True means s2 ends the episode, so its value is 0 and a2 is ignored.
        discount: factor on Q(s2, a2); default gamma (one step). A macro that ran
        k steps passes gamma**k, with r its discounted reward (semi-Markov SARSA).
        returns (td_error, step_size)'''
        discount = self.gamma if discount is None else discount
        q_next = 0.0 if terminal else self.q(s2, a2)
        td_error = r + discount * q_next - self.q(s, a)

        if self.representation == "tabular":
            step = self.alpha * td_error          # gradient is 1 at (s, a), 0 elsewhere
            self.Q[(self.encode_state(s), a)] += step
            step_size = abs(step)
        else:
            phi = self._phi(s, a)                 # dQ/dtheta = phi(s, a)
            norm2 = phi @ phi
            if norm2 == 0:
                return td_error, 0.0
            step = self.alpha * td_error * phi / norm2   # normalized so the step can't blow up
            self.theta += step
            step_size = float(np.linalg.norm(step))
        return td_error, step_size

    def decay_alpha(self, episode):
        '''same schedule as project2, but per episode instead of per pass over the data'''
        self.alpha = self.alpha_init / (1 + self.alpha_decay * episode)


# ----------------------------------------------------------------------
# Action selection: greedy placeholder
# ----------------------------------------------------------------------
def greedy(agent, s, legal_actions):
    return agent.greedy_action(s, legal_actions)


# ----------------------------------------------------------------------
# Explore-then-commit: landing utility from the belief
# ----------------------------------------------------------------------
def landing_utility(belief, sample_value=0.0):
    '''Expected end-of-mission reward of landing once on each site and then ending the
    mission (ETC doesn't retry), from the belief's expected outcome probabilities:
        good -> R_SUCCESS (if the sample is then sufficient, else R_FAIL)
        mid  -> R_SUCCESS if sample_value + SAMPLE_VALUE["mid"] >= SAMPLE_THRESHOLD, else R_FAIL
        bad  -> R_CRASH
    Fuel and time are left out: they are the same for every site once over it,
    and ETC subtracts the route's delta-v cost separately.
    Returns (n_sites,); all zeros if there is no belief.'''
    if belief is None:
        return None
    payoff = []
    for o in config.OUTCOMES:
        if o == "bad":
            payoff.append(config.R_CRASH)
        else:
            enough = sample_value + config.SAMPLE_VALUE[o] >= config.SAMPLE_THRESHOLD
            payoff.append(config.R_SUCCESS if enough else config.R_FAIL)
    return belief.outcome_probs() @ np.array(payoff, dtype=float)


# NEW (merged from the ETC version) ---------------------------------------------
def landing_payoffs(sample_value=0.0):
    '''End-of-mission reward for each landing outcome, in config.OUTCOMES order.
    The VOI code scores many possible future beliefs at once, so it needs the payoffs on their own.'''
    payoff = []
    for o in config.OUTCOMES:
        if o == "bad":
            payoff.append(config.R_CRASH)
        else:
            enough = sample_value + config.SAMPLE_VALUE[o] >= config.SAMPLE_THRESHOLD
            payoff.append(config.R_SUCCESS if enough else config.R_FAIL)
    return np.array(payoff, dtype=float)
# END NEW -------------------------------------------------------------------------


# ----------------------------------------------------------------------
# Explore-then-commit: geometry and route planning
# ----------------------------------------------------------------------
def at_node(s, catalog):
    '''True at the nodes, where orbits with the same RAAN cross.
    orbit_position puts the ascending node at u = 0 (track index 0) and the
    descending node at u = pi (track index n/2, so n must be even).'''
    n = len(catalog[s.orbit_id])
    return s.track_idx in (0, n // 2)


def orbit_moves(craft, key, cache):
    '''STAY / CHANGE_ORBIT transitions out of track point key = (orbit_id, track_idx),
    as a list of (action, next key, delta-v). Computed once through the handlers and
    cached: both actions are deterministic and depend only on the orbit geometry.
    If delta-v ever comes to depend on time or fuel used, drop the cache.'''
    if key not in cache:
        o, k = key
        s = State(Mode.ORBIT, o, k, int(craft.cat[o].sites[k]))
        acts = [Action(ActionType.STAY)]
        acts += [Action(ActionType.CHANGE_ORBIT, tuple(d)) for d in config.ORBIT_STEPS
                 if craft.cat.neighbor(o, *d) is not None]
        moves = []
        for a in acts:
            s2, _, _ = craft.handlers[a.type](s, a)
            moves.append((a, (s2.orbit_id, s2.track_idx), s2.dv_used))   # dv_used started at 0
        cache[key] = moves
    return cache[key]


def plan_routes(craft, s0, fuel_weight=1.0, fuel_limit=None, cache=None):
    '''Cheapest delta-v route from s0 to every (orbit, track point), using only STAY
    and CHANGE_ORBIT (Dijkstra). Returns dict:
        (orbit_id, track_idx) -> (cost, steps, dv_used on arrival, parent key, action)
    Cost is fuel_weight * delta-v only; STAY is free, so equal-delta-v routes go
    to the one with fewer steps. fuel_limit caps dv_used along the route.'''
    cache = {} if cache is None else cache
    start = (s0.orbit_id, s0.track_idx)
    best = {start: (0.0, 0, s0.dv_used, None, None)}
    heap = [(0.0, 0, start)]
    while heap:
        cost, steps, key = heapq.heappop(heap)
        if (cost, steps) > best[key][:2]:          # stale heap entry
            continue
        dv_used = best[key][2]
        for a, key2, dv in orbit_moves(craft, key, cache):
            if dv < 0:
                raise ValueError("plan_routes needs non-negative delta-v")
            dv2 = dv_used + dv
            if fuel_limit is not None and dv2 > fuel_limit:
                continue
            cand = (round(cost + fuel_weight * dv, 12), steps + 1)   # rounded so float noise doesn't break ties
            if key2 not in best or cand < best[key2][:2]:
                best[key2] = (*cand, dv2, key, a)
                heapq.heappush(heap, (*cand, key2))
    return best


def route_to(best, key):
    '''List of (key before action, action) from plan_routes' start to key'''
    route = []
    while best[key][3] is not None:
        _, _, _, parent, a = best[key]
        route.append((parent, a))
        key = parent
    return route[::-1]


def _default_fuel_limit():
    '''Most delta-v a commit route may use and still afford LAND at the target, and the
    take-off that ending the mission from the surface now costs (take-off accounting).'''
    vals = (config.DV_BUDGET, config.RETURN_RESERVE, config.LAND_DV, config.TAKEOFF_DV)
    return None if any(v is None for v in vals) else vals[0] - vals[1] - vals[2] - vals[3]


# ----------------------------------------------------------------------
# Explore-then-commit policy
# ----------------------------------------------------------------------
class ExploreThenCommit:
    '''
    Callable as select_action(agent, s, legal_actions). Call reset(agent) before
    every episode.

    Explore: STAY for a full lap of the current orbit. Then, at a node, step the
             inclination one notch with CHANGE_ORBIT (same RAAN). Planes with the
             same RAAN all cross at the shared nodes, so the change happens there.
    Commit:  switch to committing when the first of these happens:
               "dv_threshold"  delta-v left (budget - reserve - used) <= commit_dv
               "covered"       every site has been flown over
               "end_of_sweep"  no further plane in the sweep direction
             then fly the cheapest route to the site with the best expected utility
             minus route cost, LAND, and END_MISSION.
    Coverage is read from agent.N_s, keyed by (orbit_id, track_idx); each track
    point sits over one site, catalog[o].sites[k].
    The belief is read from agent.belief (run_episode keeps it updated from the
    observations after every propagation action).
    '''

    EXPLORE, COMMIT = "explore", "commit"

    def __init__(self, craft,
                 commit_dv=config.ETC_COMMIT_DV,
                 site_utility=landing_utility,
                 neighbors=None,
                 p_land_on_target=config.P_LAND_ON_TARGET,
                 fuel_weight=config.FUEL_WEIGHT,
                 fuel_limit=None):
        if commit_dv is None:
            raise ValueError("config.ETC_COMMIT_DV is not set yet")
        self.craft = craft
        self.catalog = craft.cat
        self.n_sites = craft.cat.n_sites
        self.commit_dv = float(commit_dv)       # commit once this much usable delta-v (or less) is left
        self.site_utility = site_utility
        self.neighbors = neighbors              # grid.neighbors (n_sites, k) for landing dispersion; None = no dispersion
        self.p_land_on_target = p_land_on_target
        self.fuel_weight = fuel_weight          # utility per unit delta-v; None = raw delta-v
        self.fuel_limit = _default_fuel_limit() if fuel_limit is None else fuel_limit
        self._moves = {}                        # orbit_moves cache, shared across episodes (geometry only)

        # at_node() puts the descending node at n // 2, so every track length must be even
        track_lens = [len(self.catalog[o]) for o in range(len(self.catalog))]
        odd = [o for o, n in enumerate(track_lens) if n % 2]
        if odd:
            raise ValueError(f"orbits {odd} have an odd number of track points; "
                             "set config.N_TRACK_POINTS to an even number")
        self.max_track_len = max(track_lens)

        # Step budget that always lets ETC finish:
        #   explore: one lap per plane plus a spare lap to reach the first node -> (n_inc + 1) * L
        #   commit:  fly the route (up to n_inc plane changes + one lap), LAND, END_MISSION -> n_inc + L + 2
        L, P = self.max_track_len, self.catalog.n_inc
        self.step_budget = (P + 1) * L + (P + L + 2)
        self._clear()

    def _clear(self):
        '''Per-episode memory'''
        self.phase = self.EXPLORE
        self.direction = None                   # +1 or -1 inclination steps, chosen on the first decision
        self.planes_flown = 0                   # orbits fully lapped this episode
        self.explore_steps = 0                  # decisions made while exploring
        self.commit_reason = None               # "dv_threshold", "covered" or "end_of_sweep"
        self.coverage_at_commit = None          # fraction of sites seen when it committed
        self.dv_left_at_commit = None
        self.route = None                       # commit route: list of (key before action, action)
        self.route_pos = 0                      # next step of the route
        self.target_key = None                  # (orbit, track point) over the target site
        self.target_site = None                 # site chosen to land on
        self.route_cost = None                  # fuel_weight * delta-v of the route
        self.replans = 0                        # times it went off route and replanned

    def reset(self, agent):
        '''Call before every episode. Clears the agent's N_s / N_sa so coverage starts at zero.'''
        agent.reset_counts()
        self._clear()

    # ---- delta-v ---------------------------------------------------------
    @staticmethod
    def dv_left(s):
        '''Usable delta-v left: budget minus the return reserve minus what's been spent.'''
        return config.DV_BUDGET - config.RETURN_RESERVE - s.dv_used

    # ---- coverage --------------------------------------------------------
    def _seen_keys(self, agent, s):
        '''(orbit_id, track_idx) points flown over this episode, including the current state
        (run_episode picks the action for s before recording it). Skips (None, None).'''
        keys = {key for key, n in agent.N_s.items() if n >= 1 and key[0] is not None}
        if s.mode == Mode.ORBIT:
            keys.add((s.orbit_id, s.track_idx))
        return keys

    def sites_seen(self, agent, s):
        '''Number of distinct sites flown over this episode.'''
        return len({int(self.catalog[o].sites[k]) for o, k in self._seen_keys(agent, s)})

    def all_sites_seen(self, agent, s):
        if len(agent.N_s) + 1 < self.n_sites:  # fewer track points flown than sites: can't be covered yet
            return False
        return self.sites_seen(agent, s) == self.n_sites

    def lap_done(self, agent, s):
        '''True once every track point on the current orbit is in N_s (current state counts).'''
        o = s.orbit_id
        return all(k == s.track_idx or agent.N_s.get((o, k), 0) >= 1    # .get so the lookup adds no entry
                   for k in range(len(self.catalog[o])))

    # ---- commit planning -------------------------------------------------
    def target_utilities(self, belief, sample_value=0.0):
        '''Expected utility of aiming at each site, (n_sites,): lands on it w.p.
        p_land_on_target, else on a uniformly random neighbor. Zeros without a belief.'''
        u = self.site_utility(belief, sample_value)
        if u is None:
            return np.zeros(self.n_sites)
        if self.neighbors is None:
            return u
        return self.p_land_on_target * u + (1 - self.p_land_on_target) * u[self.neighbors].mean(axis=1)

    def _plan(self, s, belief):
        '''Pick the site with the best expected utility minus route cost, and the route there.
        Utility and cost must be in the same units (reward vs FUEL_WEIGHT * dv).'''
        if self.route is not None:
            self.replans += 1
        fuel_weight = 1.0 if self.fuel_weight is None else self.fuel_weight
        best = plan_routes(self.craft, s, fuel_weight, self.fuel_limit, self._moves)
        cheapest = {}                           # site -> (cost, steps, key) of the cheapest track point over it
        for key, (cost, steps, _, _, _) in best.items():
            site = int(self.catalog[key[0]].sites[key[1]])
            if site not in cheapest or (cost, steps) < cheapest[site][:2]:
                cheapest[site] = (cost, steps, key)
        # best score wins; ties go to less delta-v, then fewer steps
        u = self.target_utilities(belief, s.sample_value)
        site, (cost, steps, key) = max(
            cheapest.items(),
            key=lambda item: (u[item[0]] - item[1][0], -item[1][0], -item[1][1]))
        self.target_site, self.target_key, self.route_cost = site, key, cost
        self.route, self.route_pos = route_to(best, key), 0

    def _commit_action(self, agent, s, legal_actions):
        '''Commit phase: fly the route, LAND over the target, then END_MISSION.'''
        if s.mode == Mode.LANDED:
            # TODO: retry decision (proposal decision 3) - take off and replan if the
            # sample isn't sufficient and canisters / delta-v allow it
            return Action(ActionType.END_MISSION)

        key = (s.orbit_id, s.track_idx)
        if self.route is None:
            on_route = False
        elif self.route_pos < len(self.route):
            on_route = self.route[self.route_pos][0] == key
        else:
            on_route = key == self.target_key
        if not on_route:                        # first commit step, or off route: replan from here
            self._plan(s, agent.belief)

        if self.route_pos < len(self.route):
            a = self.route[self.route_pos][1]
            self.route_pos += 1
            return a
        land = Action(ActionType.LAND)
        return land if land in legal_actions else Action(ActionType.END_MISSION)

    def _commit(self, agent, s, legal_actions, reason):
        '''Switch to the commit phase and take the first step toward the chosen site.'''
        self.phase = self.COMMIT
        self.commit_reason = reason
        self.coverage_at_commit = self.sites_seen(agent, s) / self.n_sites
        self.dv_left_at_commit = self.dv_left(s)
        return self._commit_action(agent, s, legal_actions)

    # ---- decision --------------------------------------------------------
    def __call__(self, agent, s, legal_actions):
        # 1. Observations are already in agent.belief: run_episode folds one in after
        #    every propagation action, before asking for the next action.

        # 2. Commit phase (or already on the surface): follow the plan.
        if self.phase == self.COMMIT or s.mode != Mode.ORBIT:
            return self._commit_action(agent, s, legal_actions)

        # Sweep toward the far end of the inclination grid, so the sweep covers the most planes.
        if self.direction is None:
            i = self.catalog[s.orbit_id].inc_idx
            self.direction = +1 if i < (self.catalog.n_inc - 1) / 2 else -1

        # 3. Commit triggers.
        self.explore_steps += 1
        if self.dv_left(s) <= self.commit_dv:
            return self._commit(agent, s, legal_actions, "dv_threshold")
        if self.all_sites_seen(agent, s):
            return self._commit(agent, s, legal_actions, "covered")

        # 4. Keep lapping until this orbit is done and we're at a node (plane changes only at nodes).
        if not (self.lap_done(agent, s) and at_node(s, self.catalog)):
            return Action(ActionType.STAY)

        self.planes_flown += 1
        next_plane = Action(ActionType.CHANGE_ORBIT, (self.direction, 0))
        if next_plane not in legal_actions:     # end of the inclination grid, or not affordable
            return self._commit(agent, s, legal_actions, "end_of_sweep")
        return next_plane


# ----------------------------------------------------------------------
# Reward (Euclid)
# ----------------------------------------------------------------------
def reward(s, a, s2, dv):
    '''Reward for taking a in s and landing in s2, having spent dv. Higher is better.
    returns (reward, terminal)'''
    fuel = -config.FUEL_WEIGHT * dv - config.TIME_COST

    if a.type == ActionType.LAND:
        if s2.crashed:
            return config.R_CRASH, True
        if s2.sample_value < config.SAMPLE_THRESHOLD and s2.canisters_left == 0:
            return fuel + config.R_FAIL, True
        return fuel, False

    if a.type == ActionType.END_MISSION:
        if s.sample_value >= config.SAMPLE_THRESHOLD:
            return fuel + config.R_SUCCESS, True
        return fuel + config.R_FAIL, True

    return fuel, False    # STAY, CHANGE_ORBIT, TAKE_OFF


# ----------------------------------------------------------------------
# Step and episode
# ----------------------------------------------------------------------
def step(craft, s, a, max_steps=None):
    '''applies action a in state s:
      1. the spacecraft's handler gives the transition and the delta-v spent
      2. reward() scores it
      3. after a propagation action (STAY, CHANGE_ORBIT, TAKE_OFF) the spacecraft
         observes the sites in view; the Observation is returned in info["obs"]
      4. finite horizon: at max_steps (default config.MAX_STEPS) the mission ends
         as if END_MISSION had been chosen from s2
    returns (s2, reward, info)'''
    if s.terminal:
        raise ValueError("Episode is over.")
    if a not in craft.legal_actions(s):
        raise ValueError(f"Action {a} not legal in state {s}")
    s2, dv, info = craft.handlers[a.type](s, a)
    r, terminal = reward(s, a, s2, dv)
    if terminal != s2.terminal:                   # reward() and the handlers must agree on episode end
        raise RuntimeError(f"reward() says terminal={terminal} but the handler left mode {s2.mode}")
    info = {**info, "dv": dv}

    horizon = config.MAX_STEPS if max_steps is None else max_steps
    if horizon is not None and not s2.terminal and s2.time >= horizon:
        end = Action(ActionType.END_MISSION)
        s_end, dv_end, _ = craft.handlers[end.type](s2, end)
        r_end, _ = reward(s2, end, s_end, dv_end)
        return s_end, r + r_end, {**info, "event": "timeout", "last_event": info.get("event"),
                                  "sufficient": s2.sufficient}

    if a.type in PROPAGATION_ACTIONS and not s2.terminal:
        info["obs"] = craft.observe(s2)
    elif a.type == ActionType.LAND:
        info["obs"] = LandingResult(info["touchdown"], info["outcome"])
    return s2, r, info


def run_episode(agent, craft, asteroid, select_action=greedy,
                max_steps=None, learn=True):
    '''plays one episode on `asteroid`, doing a SARSA update after every step.
    learn=False runs the same loop without updating (for evaluation).
    The belief starts at the prior, takes the first observation from the starting
    orbit, then one after every propagation action, always before the next action
    is chosen. The episode always ends in a terminal state: crash, end of mission,
    out of canisters, or timeout at the horizon.
    returns a dict of episode statistics.'''
    s = craft.reset(asteroid)
    agent.reset_belief()
    agent.observe(craft.observe(s))               # first look from the starting orbit
    a = select_action(agent, s, craft.legal_actions(s))

    total_reward, steps = 0.0, 0
    sq_td, max_step = [], 0.0
    events = []

    while not s.terminal:
        agent.record_visit(s, a)                  # every step, even with learn=False: ETC coverage reads N_s
        s2, r, info = step(craft, s, a, max_steps)
        agent.observe(info.get("obs"))            # belief update right after propagation
        terminal = s2.terminal
        a2 = None if terminal else select_action(agent, s2, craft.legal_actions(s2))

        if learn:
            td, step_size = agent.update(s, a, r, s2, a2, terminal)
            sq_td.append(td ** 2)
            max_step = max(max_step, step_size)

        total_reward += r
        steps += 1
        events.append(info.get("event"))
        s, a = s2, a2

    return {
        "total_reward": total_reward,
        "steps": steps,
        "final_state": s,
        "outcome": events[-1] if events else None,   # crash / end_mission / out_of_canisters / timeout
        "n_observations": agent.n_observations,
        "loss": 0.5 * float(np.mean(sq_td)) if sq_td else math.nan,
        "max_step": max_step,                     # project2's delta_theta, per episode
        "events": events,
    }


# ----------------------------------------------------------------------
# Macro-actions (free flight)
# ----------------------------------------------------------------------
class MacroType(Enum):
    TURN_COAST = auto()        # turn by turn_deg (0 = no burn), then coast so the macro lasts `coast` steps
    LAND_AND_SAMPLE = auto()   # LAND on the site below, then TAKE_OFF if still on the surface
    END_MISSION = auto()


@dataclass(frozen=True)
class Macro:
    type: MacroType
    turn_deg: float = 0.0
    coast: int = 0


def legal_macros(craft, s):
    '''Macros available in s (a FreeState), for craft (a FreeSpacecraft).
    TURN_COAST(theta, k) for every affordable heading change in craft.turn_angles plus 0,
    and every k in config.COAST_STEPS. LAND_AND_SAMPLE needs a canister and enough
    delta-v for both the landing and the take-off that always follows it.'''
    if s.terminal:
        return []
    if s.mode != Mode.ORBIT:                       # not reached between macros; kept for safety
        return [Macro(MacroType.END_MISSION)]
    # NEW ----------------------------------------------------------------------
    if config.END_WHEN_SUFFICIENT and s.sufficient:  # a sufficient sample is in hand: the only choice is to go home
        return [Macro(MacroType.END_MISSION)]
    # END NEW ----------------------------------------------------------------------
    usable = config.DV_BUDGET - config.RETURN_RESERVE
    turns = [0.0] + [th for th in craft.turn_angles
                     if s.dv_used + craft.turn_dv(th) <= usable]
    macros = [Macro(MacroType.TURN_COAST, th, k) for th in turns for k in config.COAST_STEPS]
    if s.canisters_left > 0 and s.dv_used + config.LAND_DV + config.TAKEOFF_DV <= usable:
        macros.append(Macro(MacroType.LAND_AND_SAMPLE))
    macros.append(Macro(MacroType.END_MISSION))
    return macros


def execute_macro(agent, craft, s, macro, max_steps=None):
    '''Runs one macro as primitive steps through step(), folding every observation
    into the belief as it happens. Stops early if the episode ends.
    returns (s_end, discounted_reward, raw_reward, n_steps, events), where
    discounted_reward = r_1 + gamma r_2 + ... + gamma^(k-1) r_k.'''
    R_disc, R_raw, k, events = 0.0, 0.0, 0, []

    def do(s, a):
        nonlocal R_disc, R_raw, k
        s2, r, info = step(craft, s, a, max_steps)
        agent.observe(info.get("obs"))
        R_disc += agent.gamma ** k * r
        R_raw += r
        k += 1
        events.append(info.get("event"))
        return s2

    if macro.type == MacroType.TURN_COAST:
        first = (Action(ActionType.TURN, macro.turn_deg) if macro.turn_deg != 0
                 else Action(ActionType.STAY))
        s = do(s, first)
        for _ in range(macro.coast - 1):
            if s.terminal:
                break
            s = do(s, Action(ActionType.STAY))
    elif macro.type == MacroType.LAND_AND_SAMPLE:
        s = do(s, Action(ActionType.LAND))
        if s.mode == Mode.LANDED:                  # survived: always take off again
            s = do(s, Action(ActionType.TAKE_OFF))
    else:
        s = do(s, Action(ActionType.END_MISSION))
    return s, R_disc, R_raw, k, events


def random_macro(agent, s, macros):
    '''uniformly random macro (a baseline, and for testing)'''
    return macros[int(agent.rng.integers(len(macros)))]


# ----------------------------------------------------------------------
# Free-flight explore-then-commit: an expert to learn from
# ----------------------------------------------------------------------
class FreeFlightETC:
    """ETC's strategy expressed in free-flight macros, usable anywhere a macro selector
    is: run_macro_episode(agent, craft, asteroid, select_macro=FreeFlightETC(craft)).
    Uses only the belief and geometry (never the true site quality), so a network
    seeing the same inputs can imitate it.

    Explore: the starting point is the "node". Coast one full lap back to it, then
             turn by ETC_FREE_SWEEP_DEG there; a heading change at the node is an
             inclination change, so the planes all cross at the node, like ETC's sweep.
    Commit:  when usable delta-v left <= ETC_COMMIT_DV, or the sweep has covered 180 deg,
             or the next plane change is unaffordable. Then pick the site with the best
             expected landing utility minus the fuel cost of aiming at it, re-aim each
             decision (turn = bearing rounded to the turn grid; coast = the longest
             COAST_STEPS entry that doesn't overshoot), LAND_AND_SAMPLE once it is
             directly below, and END_MISSION once the sample is sufficient. A partial
             sample retargets while canisters remain.
    NEW (free-flight VOI): with use_voi, it also commits (reason "voi") at any explore
             decision (twice per lap) where no lookahead of the sweep (VOI_LOOKAHEAD_LAPS)
             has value of information above its delta-v cost + VOI_MARGIN. Same math as
             the removed catalog ETC's VOI (textbook eq. 6.9), on the free-flight sweep path.
    Resets itself at the start of each episode (s.time == 0)."""

    EXPLORE, COMMIT = "explore", "commit"

    def __init__(self, craft, sweep_deg=None, commit_dv=None, max_commit_decisions=30,
                 # NEW (free-flight VOI) - arguments for the VOI commit rule; None = config value
                 use_voi=None, voi_lookahead_laps=None, voi_samples=None, voi_margin=None, seed=None,
                 # END NEW
                 ):
        self.craft = craft
        self.sweep_deg = config.ETC_FREE_SWEEP_DEG if sweep_deg is None else sweep_deg
        self.commit_dv = config.ETC_COMMIT_DV if commit_dv is None else commit_dv
        if self.commit_dv is None:
            raise ValueError("config.ETC_COMMIT_DV is not set yet")
        j = self.sweep_deg / config.TURN_STEP_DEG
        if abs(j - round(j)) > 1e-9 or abs(self.sweep_deg) > config.TURN_MAX_DEG:
            raise ValueError("ETC_FREE_SWEEP_DEG must be a multiple of TURN_STEP_DEG, at most TURN_MAX_DEG")
        self.sweep_turn = round(round(j) * config.TURN_STEP_DEG, 9)   # same value legal_macros uses
        self.lap = config.N_TRACK_POINTS
        self.max_commit_decisions = max_commit_decisions
        # NEW (free-flight VOI) ----------------------------------------------------------------------
        self.use_voi = config.ETC_USE_VOI if use_voi is None else bool(use_voi)
        laps = config.VOI_LOOKAHEAD_LAPS if voi_lookahead_laps is None else voi_lookahead_laps
        self.voi_lookahead = sorted({max(1, round(f * self.lap)) for f in laps})   # lookaheads in steps
        self.voi_samples = config.VOI_SAMPLES if voi_samples is None else voi_samples   # Monte Carlo samples
        self.voi_margin = config.VOI_MARGIN if voi_margin is None else voi_margin
        self.rng = np.random.default_rng(seed)  # own generator, so VOI sampling doesn't change sensor/landing noise
        # END NEW ----------------------------------------------------------------------
        self._clear()

    def _clear(self):
        self.phase = self.EXPLORE
        self.t_plane = 0                 # time the current plane started (at the node)
        self.swept = 0.0                 # degrees of plane rotation so far
        self.target = None
        self.commit_decisions = 0        # decisions spent chasing the current target
        self.commit_reason = None
        self.fallback_landings = 0       # landings made because the target was never reached
        self.voi_log = []                # NEW (free-flight VOI): (time, lookahead steps, VOI, cost of that exploration)

    @staticmethod
    def _coast(n):
        '''longest COAST_STEPS entry <= n (at least the shortest one)'''
        fits = [k for k in config.COAST_STEPS if k <= n]
        return max(fits) if fits else min(config.COAST_STEPS)

    def _turn_value(self, deg):
        '''deg rounded to the turn grid and clipped, as the exact value legal_macros uses'''
        kmax = int(round(config.TURN_MAX_DEG / config.TURN_STEP_DEG))
        j = int(np.clip(round(deg / config.TURN_STEP_DEG), -kmax, kmax))
        return 0.0 if j == 0 else round(j * config.TURN_STEP_DEG, 9)

    def __call__(self, agent, s, legal):
        if s.time == 0:
            self._clear()
        legal_set = set(legal)
        # NEW (free-flight VOI) ----------------------------------------------------------------------
        # at every explore decision (twice per lap): commit once more mapping isn't worth its delta-v
        if (self.phase == self.EXPLORE and self.use_voi and agent.belief is not None
                and self.voi_says_commit(agent, s)):
            self.phase, self.commit_reason = self.COMMIT, "voi"
        # END NEW ----------------------------------------------------------------------
        if self.phase == self.EXPLORE:
            m = self._explore(s, legal_set)
            if m is not None:
                return m
        return self._commit(agent, s, legal_set)

    # NEW (free-flight VOI) ----------------------------------------------------------------------
    # ---- value of information ----------------------------------------------
    # VOI(O' | o) = E_o'[ EU*(o, o') ] - EU*(o)                       (textbook eq. 6.9)
    #   EU*(o):  best expected utility of committing now = max over sites of
    #            landing utility minus FUEL_WEIGHT * delta-v to aim at it (what _commit picks)
    #   O':      the readings the sweep would take over the next h steps
    # Keep exploring while VOI - (fuel + time cost of those h steps) > VOI_MARGIN for some h.
    # Same as the removed catalog ETC's value_of_information, but the path is the free-flight sweep
    # and there is no landing dispersion (FreeFlightETC's own commit ignores it too).

    def site_values(self, mu, var, belief, sample_value):
        """Expected landing utility of each site from latent means / variances (..., n): same math
        as landing_utility, for a whole batch of possible future beliefs at once."""
        f = mu[..., None] + np.sqrt(var)[..., None] * belief._x                 # quadrature nodes (..., n, Q)
        probs = np.einsum("q,...qj->...j", belief._w, outcome_probs(100 * norm.cdf(f)))   # (..., n, 3)
        return probs @ landing_payoffs(sample_value)                             # (..., n)

    def explore_path(self, s, n_steps):
        """Ground-track points (unit vectors) of the next n_steps of the sweep, as _explore would
        fly it (finish the lap, turn by sweep_turn at the node, ...), and the delta-v it spends.
        Stops where _explore would commit (dv threshold, 180 deg swept, unaffordable turn)."""
        from orbits import coast, turn_normal
        usable = config.DV_BUDGET - config.RETURN_RESERVE
        n, p = s.n, s.p
        t_plane, swept, dv = s.time - self.t_plane, self.swept, 0.0
        path = []
        for _ in range(n_steps):
            if t_plane >= self.lap:                                              # at the node: next plane
                d = self.craft.turn_dv(self.sweep_turn)
                if (usable - s.dv_used - dv <= self.commit_dv or swept >= 180
                        or s.dv_used + dv + d > usable):
                    break
                n = turn_normal(n, p, np.radians(self.sweep_turn))
                dv, swept, t_plane = dv + d, swept + abs(self.sweep_deg), 0
            p = coast(n, p, self.craft.step_rad)
            t_plane += 1
            path.append(p)
        return path, dv

    def planned_readings(self, path):
        """Sites and noise stds of every reading the sensor would take along path (where it would
        look and how precisely; nothing about what it would read)."""
        sites, sigmas = [], []
        for p in path:
            idx, off = sites_in_view(self.craft.site_vecs, p, config.OBS_RADIUS)
            sites.append(idx)
            sigmas.append(noise_sigma(off, config.OBS_RADIUS, config.OBS_SIGMA_NADIR, config.OBS_SIGMA_EDGE))
        return np.concatenate(sites), np.concatenate(sigmas)

    def value_of_information(self, belief, v, sigmas, cost, eu_now, sample_value):
        """textbook eq. 6.9, by Monte Carlo over the readings at sites v (noise stds sigmas)"""
        Sigma, mu = belief.Sigma, belief.mu
        C = Sigma[:, v]                                             # (n, m)
        S = C[v, :] + np.diag(sigmas ** 2)                          # predicted covariance of the readings (m, m)
        G = np.linalg.solve(S, C.T).T                               # Kalman gain C S^-1, (n, m)
        var_post = np.maximum(np.diag(Sigma) - np.einsum("ij,ij->i", G, C), 1e-12)   # doesn't depend on the readings
        innov = self.rng.standard_normal((self.voi_samples, len(v))) @ np.linalg.cholesky(S).T
        mu_post = mu + innov @ G.T                                  # (M, n) possible future means
        u = self.site_values(mu_post, var_post[None, :], belief, sample_value)
        eu_later = np.max(u - cost, axis=1)                         # EU*(o, o') for each sampled future
        return float(eu_later.mean() - eu_now)

    def voi_says_commit(self, agent, s):
        """True when no lookahead's VOI exceeds its cost + VOI_MARGIN: stop mapping and commit."""
        belief = agent.belief
        cost = config.FUEL_WEIGHT * self.craft.reach_dv(s)
        eu_now = float(np.max(self.site_values(belief.mu, belief.var(), belief, s.sample_value) - cost))
        best_net = -np.inf
        for h in self.voi_lookahead:
            path, dv = self.explore_path(s, h)
            if not path:
                continue
            v, sig = self.planned_readings(path)
            voi = self.value_of_information(belief, v, sig, cost, eu_now, s.sample_value)
            info_cost = config.FUEL_WEIGHT * dv + config.TIME_COST * len(path)
            best_net = max(best_net, voi - info_cost)
            self.voi_log.append((s.time, h, voi, info_cost))
        return best_net <= self.voi_margin
    # END NEW ----------------------------------------------------------------------

    def _explore(self, s, legal_set):
        dv_left = config.DV_BUDGET - config.RETURN_RESERVE - s.dv_used
        reason = ("dv_threshold" if dv_left <= self.commit_dv else
                  "end_of_sweep" if self.swept >= 180 else None)
        remaining = self.lap - (s.time - self.t_plane)
        if reason is None and remaining > 0:                      # finish the lap
            return Macro(MacroType.TURN_COAST, 0.0, self._coast(remaining))
        if reason is None:                                        # at the node: next plane
            m = Macro(MacroType.TURN_COAST, self.sweep_turn, self._coast(self.lap))
            if m in legal_set:
                self.t_plane = s.time
                self.swept += abs(self.sweep_deg)
                return m
            reason = "unaffordable"
        self.phase, self.commit_reason = self.COMMIT, reason
        return None

    def _commit(self, agent, s, legal_set):
        end = Macro(MacroType.END_MISSION)
        land = Macro(MacroType.LAND_AND_SAMPLE)
        if s.sufficient or agent.belief is None:
            return end
        if self.target is None:
            U = landing_utility(agent.belief, s.sample_value)
            self.target = int(np.argmax(U - config.FUEL_WEIGHT * self.craft.reach_dv(s)))
            self.commit_decisions = 0
        self.commit_decisions += 1

        if s.site == self.target or self.commit_decisions > self.max_commit_decisions:
            if land not in legal_set:
                return end
            if s.site != self.target:
                self.fallback_landings += 1
            self.target = None                                    # retarget after the landing
            return land

        bearing, arc = self.craft.site_bearings(s)
        th = self._turn_value(np.degrees(bearing[self.target]))
        k = self._coast(max(1, int(round(arc[self.target] / self.craft.step_rad))))
        m = Macro(MacroType.TURN_COAST, th, k)
        return m if m in legal_set else Macro(MacroType.TURN_COAST, 0.0, k)


# ----------------------------------------------------------------------
# Belief-based reward shaping (training only)
# ----------------------------------------------------------------------
class BeliefShaping:
    '''Potential-based shaping, textbook eq. 17.15: the learner trains on
        R + gamma^k beta(s') - beta(s)
    which leaves the optimal policy unchanged. The potential uses the agent's belief
    only, so the agent's Q-function can learn to predict it:
        beta(s) = scale * max_i [ U_i - FUEL_WEIGHT * dv_to_aim_at_i ]
    U_i is landing_utility (expected end-of-mission reward of landing on site i).
    beta = 0 when terminal, so everything earned is given back at mission end.'''

    def __init__(self, craft, scale=None):
        self.craft = craft
        self.scale = config.SHAPING_SCALE if scale is None else scale
        if self.scale is None:
            raise ValueError("config.SHAPING_SCALE is not set (None means shaping is off)")

    def potential(self, belief, s):
        if belief is None or s.terminal or s.mode != Mode.ORBIT:
            return 0.0
        U = landing_utility(belief, s.sample_value)
        value = U - config.FUEL_WEIGHT * self.craft.reach_dv(s)
        return float(self.scale * value.max())


def make_shaping(craft):
    '''BeliefShaping if config.SHAPING_SCALE is set, else None (shaping off)'''
    return None if config.SHAPING_SCALE is None else BeliefShaping(craft)


# ----------------------------------------------------------------------
# Macro episode (semi-Markov SARSA)
# ----------------------------------------------------------------------
def run_macro_episode(agent, craft, asteroid, select_macro=random_macro,
                      max_steps=None, learn=True, shaping=None):
    '''Plays one episode on `asteroid` in free flight, one macro per decision, with a
    semi-Markov SARSA update after each macro:
        target = R + gamma^k Q(s', m')            (R = discounted reward over its k steps)
    With shaping, R becomes R + gamma^k beta(s') - beta(s); total_reward is always unshaped.
    Free flight can coast forever at no delta-v cost, so a horizon is required.'''
    horizon = config.MAX_STEPS if max_steps is None else max_steps
    if horizon is None:
        raise ValueError("free flight needs a horizon: pass max_steps or set config.MAX_STEPS")

    s = craft.reset(asteroid)
    agent.reset_belief()
    agent.observe(craft.observe(s))
    m = select_macro(agent, s, legal_macros(craft, s))
    beta = shaping.potential(agent.belief, s) if shaping else 0.0

    total_reward = total_shaped = 0.0
    decisions = steps = 0
    sq_td, events = [], []
    while not s.terminal:
        s2, R, R_raw, k, ev = execute_macro(agent, craft, s, m, horizon)
        discount = agent.gamma ** k
        beta2 = shaping.potential(agent.belief, s2) if shaping else 0.0
        R_train = R + discount * beta2 - beta
        terminal = s2.terminal
        m2 = None if terminal else select_macro(agent, s2, legal_macros(craft, s2))
        if learn:
            td, _ = agent.update(s, m, R_train, s2, m2, terminal, discount=discount)
            sq_td.append(td ** 2)

        total_reward += R_raw
        total_shaped += R_train
        decisions += 1
        steps += k
        events.extend(ev)
        s, m, beta = s2, m2, beta2

    return {
        "total_reward": total_reward,             # unshaped, undiscounted sum of rewards
        "total_shaped_reward": total_shaped,      # what the learner saw (discounted within macros)
        "decisions": decisions,
        "steps": steps,
        "final_state": s,
        "outcome": events[-1] if events else None,
        "n_observations": agent.n_observations,
        "loss": 0.5 * float(np.mean(sq_td)) if sq_td else math.nan,
        "events": events,
    }


# ----------------------------------------------------------------------
# Training with explore-then-commit
# ----------------------------------------------------------------------
def train_etc(agent, craft, asteroids, etc, n_episodes, max_steps=None):
    '''Runs n_episodes with ETC choosing actions, cycling through asteroids, with
    SARSA learning Q along the way (so Q estimates the value of following ETC).
    Returns one dict per episode: run_episode's stats plus ETC's diagnostics.'''
    horizon = config.MAX_STEPS if max_steps is None else max_steps
    if horizon is None or horizon < etc.step_budget:   # too short a horizon and ETC never commits
        horizon = etc.step_budget
    history = []
    for episode in range(n_episodes):
        asteroid = asteroids[episode % len(asteroids)]
        etc.reset(agent)                          # fresh N_s and phase for this asteroid
        stats = run_episode(agent, craft, asteroid, select_action=etc,
                            max_steps=horizon, learn=True)
        agent.decay_alpha(episode)
        stats.update(
            planes_flown=etc.planes_flown,
            explore_steps=etc.explore_steps,
            commit_reason=etc.commit_reason,      # None: never committed (cut off by the horizon)
            coverage_at_commit=etc.coverage_at_commit,
            dv_left_at_commit=etc.dv_left_at_commit,
            target_site=etc.target_site,
            route_cost=etc.route_cost,
            replans=etc.replans,
        )
        history.append(stats)
    return history


# Example:
#
# from asteroid import build_grid, generate_asteroids
# from orbits import OrbitCatalog, Spacecraft
# grid = build_grid()
# craft = Spacecraft(OrbitCatalog(grid), seed=config.SEED)
# from belief import CorrelatedBelief, update_belief
# agent = SarsaAgent(seed=config.SEED, belief_init=lambda: CorrelatedBelief(grid),
#                    belief_update=update_belief)
# etc = ExploreThenCommit(craft, neighbors=grid.neighbors)
# history = train_etc(agent, craft,
#                     generate_asteroids(config.N_TRAIN_ASTEROIDS, seed=config.SEED, grid=grid),
#                     etc, n_episodes=config.N_EPISODES)
#
# Evaluation: etc.reset(agent), then run_episode(agent, craft, asteroid, select_action=etc, learn=False).
#
# Open items
# 1. encode_state / features don't use the belief yet, so SARSA's Q can't tell good
#    sites from bad ones (see the feature discussion: mean / std at the site below,
#    at the best site, distance to it, overall map uncertainty).
# 2. No retry after a partial sample: LANDED always ends the mission (see _commit_action).
# 3. greedy alone still lands immediately: STAY / CHANGE_ORBIT get negative Q while
#    Q(s, LAND) stays 0. Same fix as 1.
# 4. The sweep only goes one way from the start orbit, so a start in the middle of
#    the inclination grid covers about half the planes before "end_of_sweep".
