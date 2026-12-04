"""
qnet.py: a neural Q-function over the free-flight macros, and the agent that trains it.

Pieces
    MacroInputs   turns (state, belief) into network inputs, all measured from the spacecraft:
                  per-site features, spacecraft features, and for each TURN_COAST macro the
                  sites its path will see and the site where it ends
    QNet          site embedding -> message passing over the neighbor graph -> one shared
                  head that scores every TURN_COAST macro by the sites along its path,
                  plus heads for LAND_AND_SAMPLE and END_MISSION
    DQNAgent      epsilon-greedy over legal macros (exploration picks the macro type first,
                  so landing and ending get tried), experience replay, a target network,
                  and the semi-Markov Q-learning target  R + gamma^k max_m' Q_target(s', m')
    train_dqn     trains with any macro selector: dqn_select (the network's own choices)
                  or expert_select(expert) (an expert chooses, e.g. agent.FreeFlightETC;
                  its choices also get a large-margin imitation loss)
    train_from_expert   train_dqn with an expert choosing
    save_checkpoint / load_checkpoint   weights + optimizer + architecture + feature names
                  + the config values the inputs depend on, in one .pt file

The turn head is shared across headings, so the same weights work if TURN_STEP_DEG,
TURN_MAX_DEG or COAST_STEPS change: there are just more or fewer paths to score.

Usage
    agent = DQNAgent(craft, grid, max_steps, belief_init=lambda: CorrelatedBelief(grid),
                     belief_update=update_belief)
    train_from_expert(agent, craft, asteroids, FreeFlightETC(craft), n_episodes=300)   # optional
    history = train_dqn(agent, craft, asteroids, n_episodes, max_steps)               # dqn_select
    save_checkpoint(agent, "qnet.pt")
"""

import math
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from agent import (Macro, MacroType, belief_init_placeholder, belief_update_placeholder,
                   landing_utility, legal_macros, run_macro_episode)
from orbits import Mode, coast, turn_normal

SITE_FEATURES = ("sin_bearing", "cos_bearing", "arc", "reach_dv", "mean", "std", "utility", "in_view")
GLOBAL_FEATURES = ("dv_left", "canisters_left", "sample", "time", "mean_std", "best_utility")
TURN_FEATURES = ("turn_dv", "coast", "turn")

# config values the inputs (or the macro set) depend on; recorded in every checkpoint
CONFIG_KEYS = ("N_SITES", "N_TRACK_POINTS", "OBS_RADIUS", "TURN_STEP_DEG", "TURN_MAX_DEG",
               "COAST_STEPS", "N_LANDING_NEIGHBORS", "DV_BUDGET", "RETURN_RESERVE",
               "R_SUCCESS", "R_FAIL", "R_CRASH", "ORBIT_RADIUS", "GAMMA",
               # NEW ----------------------------------------------------------------------
               # was: "GAMMA")  (the tuple ended here)
               "DQN_REWARD_SCALE",   # recorded so a checkpoint says which units its Q-values are in
               "FUEL_WEIGHT")        # so loading a checkpoint trained at another fuel weight warns
               # END NEW ----------------------------------------------------------------------


# =============================================================================
# Inputs
# =============================================================================
def all_macros(craft):
    '''The fixed macro order the network outputs follow: every TURN_COAST(theta, k)
    (theta = 0 first, then craft.turn_angles; k over COAST_STEPS), then LAND_AND_SAMPLE,
    then END_MISSION. Matches legal_macros().'''
    thetas = [0.0] + list(craft.turn_angles)
    turns = [Macro(MacroType.TURN_COAST, th, k) for th in thetas for k in config.COAST_STEPS]
    return turns + [Macro(MacroType.LAND_AND_SAMPLE), Macro(MacroType.END_MISSION)]


class MacroInputs:
    '''Builds the network inputs for a FreeState and belief. All arrays are numpy.'''

    def __init__(self, craft, max_steps):
        self.craft = craft
        self.max_steps = max_steps
        self.sites = craft.site_vecs
        self.macros = all_macros(craft)
        self.index = {m: i for i, m in enumerate(self.macros)}
        self.n_turn = len(self.macros) - 2
        self.thetas = np.radians([0.0] + list(craft.turn_angles))
        self.coasts = np.asarray(config.COAST_STEPS)
        self.cos_r = np.cos(config.OBS_RADIUS)
        self.usable = config.DV_BUDGET - config.RETURN_RESERVE
        self.r_scale = max(abs(config.R_SUCCESS), abs(config.R_CRASH))

    def paths(self, s):
        '''For every TURN_COAST macro: which sites its path sees (within OBS_RADIUS of any
        position it passes, or the nearest site when none is), and the site where it ends.
        Follows execute_macro: the first step turns and coasts, then it coasts k - 1 more.
        returns mask (n_turn, n_sites) bool, end (n_turn,) int'''
        n, p = s.n, s.p
        K = int(self.coasts.max())
        steps = self.craft.step_rad * np.arange(1, K + 1)                     # (K,)
        normals = np.stack([turn_normal(n, p, th) if th != 0 else n for th in self.thetas])
        t = np.cross(normals, p)                                              # (T, 3) new velocities
        pos = (np.cos(steps)[None, :, None] * p
               + np.sin(steps)[None, :, None] * t[:, None, :])                # (T, K, 3)
        dots = pos @ self.sites.T                                             # (T, K, n)
        seen = dots >= self.cos_r
        nearest = dots.argmax(axis=2)                                         # (T, K)
        np.put_along_axis(seen, nearest[..., None], True, axis=2)             # nearest site is always seen
        seen = np.logical_or.accumulate(seen, axis=1)                         # seen at any step so far
        mask = seen[:, self.coasts - 1].reshape(-1, self.sites.shape[0])       # (T * len(coasts), n)
        end = nearest[:, self.coasts - 1].reshape(-1)
        return mask, end

    def build(self, s, belief, legal):
        '''Network inputs for state s, plus the legal-macro mask.'''
        craft = self.craft
        bearing, arc = craft.site_bearings(s)
        reach = craft.reach_dv(s)
        if belief is None:
            mu = np.zeros(len(arc)); sd = np.ones(len(arc)); U = np.zeros(len(arc))
        else:
            mu, sd = belief.mean(), belief.std()
            U = landing_utility(belief, s.sample_value)
        X = np.stack([np.sin(bearing), np.cos(bearing), arc / np.pi, reach / self.usable,
                      mu, sd, U / self.r_scale, (arc <= config.OBS_RADIUS).astype(float)], axis=1)
        g = np.array([(self.usable - s.dv_used) / self.usable,
                      s.canisters_left / config.N_CANISTERS,
                      s.sample_value / config.SAMPLE_THRESHOLD,
                      s.time / self.max_steps,
                      sd.mean(),
                      U.max() / self.r_scale])
        mask, end = self.paths(s)
        th_deg = np.repeat(np.degrees(self.thetas), len(self.coasts))
        k = np.tile(self.coasts, len(self.thetas))
        turn_dv = np.array([craft.turn_dv(t) if t != 0 else 0.0 for t in th_deg])
        extra = np.stack([turn_dv / self.usable, k / self.coasts.max(),
                          th_deg / config.TURN_MAX_DEG], axis=1)
        legal_mask = np.zeros(len(self.macros), dtype=bool)
        legal_mask[[self.index[m] for m in legal]] = True
        return {"X": X.astype(np.float32), "g": g.astype(np.float32),
                "extra": extra.astype(np.float32), "path_mask": mask, "end": end,
                "below": int(s.site), "legal": legal_mask}


# =============================================================================
# Network
# =============================================================================
def mlp(d_in, hidden, d_out):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, d_out))


class MessagePassing(nn.Module):
    '''One round: each site combines its own vector with the mean of its neighbors'.'''

    def __init__(self, hidden):
        super().__init__()
        self.update = mlp(2 * hidden, hidden, hidden)

    def forward(self, h, nbrs):                        # h (B, n, H), nbrs (n, k)
        msg = h[:, nbrs].mean(dim=2)                   # (B, n, k, H) -> (B, n, H)
        return h + self.update(torch.cat([h, msg], dim=-1))


class QNet(nn.Module):
    '''Q(s, m) for every macro, with TURN_COAST macros scored by the sites along their paths.'''

    def __init__(self, neighbors, d_site=len(SITE_FEATURES), d_global=len(GLOBAL_FEATURES),
                 d_turn=len(TURN_FEATURES), hidden=None, rounds=None):
        super().__init__()
        hidden = config.DQN_HIDDEN if hidden is None else hidden
        rounds = config.DQN_ROUNDS if rounds is None else rounds
        self.arch = dict(d_site=d_site, d_global=d_global, d_turn=d_turn,
                         hidden=hidden, rounds=rounds)
        self.register_buffer("nbrs", torch.as_tensor(np.asarray(neighbors), dtype=torch.long))
        self.embed = mlp(d_site, hidden, hidden)
        self.mp = nn.ModuleList(MessagePassing(hidden) for _ in range(rounds))
        self.attn = nn.Linear(hidden, 1)               # how much each site matters
        self.turn_head = mlp(3 * hidden + d_global + d_turn, hidden, 1)
        self.land_head = mlp(hidden + d_global, hidden, 1)
        self.end_head = mlp(hidden + d_global, hidden, 1)

    def forward(self, X, g, path_mask, end, extra, below):
        '''X (B, n, d_site), g (B, d_global), path_mask (B, T, n) bool, end (B, T) long,
        extra (B, T, d_turn), below (B,) long  ->  q (B, T + 2): turns, then land, then end.'''
        B, n, _ = X.shape
        h = self.embed(X)
        for layer in self.mp:
            h = layer(h, self.nbrs)                    # (B, n, H)
        logits = self.attn(h).squeeze(-1)              # (B, n)

        # whole-map summary, for END_MISSION
        z = (torch.softmax(logits, dim=1).unsqueeze(-1) * h).sum(dim=1)          # (B, H)

        # each TURN_COAST path: mean of the sites it sees, attention over them, where it ends
        m = path_mask.float()
        path_mean = (m @ h) / m.sum(-1, keepdim=True).clamp(min=1.0)             # (B, T, H)
        w = torch.softmax(logits.unsqueeze(1).masked_fill(~path_mask, -1e9), dim=-1)
        path_attn = w @ h                                                         # (B, T, H)
        H = h.shape[-1]
        h_end = torch.gather(h, 1, end.unsqueeze(-1).expand(-1, -1, H))          # (B, T, H)
        g_rep = g.unsqueeze(1).expand(-1, path_mask.shape[1], -1)
        q_turn = self.turn_head(torch.cat([path_mean, path_attn, h_end, g_rep, extra], -1)).squeeze(-1)

        h_below = h[torch.arange(B), below]                                       # (B, H)
        q_land = self.land_head(torch.cat([h_below, g], -1))
        q_end = self.end_head(torch.cat([z, g], -1))
        return torch.cat([q_turn, q_land, q_end], dim=1)


# =============================================================================
# Replay buffer
# =============================================================================
class ReplayBuffer:
    '''Ring buffer of macro transitions. Path masks are bit-packed (~3.8 kB per state).'''

    def __init__(self, capacity, n_sites, n_turn, n_macros):
        self.capacity, self.n_sites, self.n_turn = capacity, n_sites, n_turn
        self.size = self.pos = 0
        packed = math.ceil(n_turn * n_sites / 8)

        def state_arrays():
            return {"X": np.zeros((capacity, n_sites, len(SITE_FEATURES)), np.float16),
                    "g": np.zeros((capacity, len(GLOBAL_FEATURES)), np.float32),
                    "extra": np.zeros((capacity, n_turn, len(TURN_FEATURES)), np.float16),
                    "path_mask": np.zeros((capacity, packed), np.uint8),
                    "end": np.zeros((capacity, n_turn), np.int16),
                    "below": np.zeros(capacity, np.int16),
                    "legal": np.zeros((capacity, n_macros), bool)}
        self.s, self.s2 = state_arrays(), state_arrays()
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.discount = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, bool)
        self.expert = np.zeros(capacity, bool)      # chosen by an expert: gets the margin loss

    def _put(self, arrays, i, f):
        for key in ("X", "g", "extra", "end", "below", "legal"):
            arrays[key][i] = f[key]
        arrays["path_mask"][i] = np.packbits(f["path_mask"].reshape(-1))

    def add(self, f, a, r, discount, f2, done, expert=False):
        i = self.pos
        self._put(self.s, i, f)
        if f2 is not None:
            self._put(self.s2, i, f2)
        self.a[i], self.r[i], self.discount[i], self.done[i] = a, r, discount, done
        self.expert[i] = expert
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _batch(self, arrays, idx):
        bits = np.unpackbits(arrays["path_mask"][idx], axis=1, count=self.n_turn * self.n_sites)
        return {"X": torch.as_tensor(arrays["X"][idx], dtype=torch.float32),
                "g": torch.as_tensor(arrays["g"][idx]),
                "extra": torch.as_tensor(arrays["extra"][idx], dtype=torch.float32),
                "path_mask": torch.as_tensor(bits.reshape(len(idx), self.n_turn, self.n_sites).astype(bool)),
                "end": torch.as_tensor(arrays["end"][idx], dtype=torch.long),
                "below": torch.as_tensor(arrays["below"][idx], dtype=torch.long),
                "legal": torch.as_tensor(arrays["legal"][idx])}

    _FIELDS = ("a", "r", "discount", "done", "expert")

    def state(self):
        '''the filled part of the buffer as flat numpy arrays (for saving)'''
        n = self.size
        out = {f"s_{k}": v[:n] for k, v in self.s.items()}
        out.update({f"s2_{k}": v[:n] for k, v in self.s2.items()})
        out.update({k: getattr(self, k)[:n] for k in self._FIELDS})
        return out

    def load_state(self, d):
        n = len(d["a"])
        if n > self.capacity:
            raise ValueError(f"saved buffer has {n} transitions, capacity is {self.capacity}")
        for k in self.s:
            self.s[k][:n] = d[f"s_{k}"]
            self.s2[k][:n] = d[f"s2_{k}"]
        for k in self._FIELDS:
            getattr(self, k)[:n] = d[k]
        self.size, self.pos = n, n % self.capacity

    def sample(self, batch_size, rng):
        idx = rng.integers(self.size, size=batch_size)
        return (self._batch(self.s, idx), torch.as_tensor(self.a[idx]),
                torch.as_tensor(self.r[idx]), torch.as_tensor(self.discount[idx]),
                self._batch(self.s2, idx), torch.as_tensor(self.done[idx]),
                torch.as_tensor(self.expert[idx]))


# NEW ----------------------------------------------------------------------
def _cat(b1, b2):
    '''join two sampled batches (tuples of tensors / dicts of tensors) along the batch axis'''
    return tuple({k: torch.cat([x[k], y[k]]) for k in x} if isinstance(x, dict) else torch.cat([x, y])
                 for x, y in zip(b1, b2))
# END NEW ----------------------------------------------------------------------


def _to_batch(f):
    '''one state's inputs (numpy) -> a batch of one (torch)'''
    return {"X": torch.as_tensor(f["X"])[None], "g": torch.as_tensor(f["g"])[None],
            "extra": torch.as_tensor(f["extra"])[None],
            "path_mask": torch.as_tensor(f["path_mask"])[None],
            "end": torch.as_tensor(f["end"], dtype=torch.long)[None],
            "below": torch.as_tensor([f["below"]], dtype=torch.long),
            "legal": torch.as_tensor(f["legal"])[None]}


def _q(net, b):
    return net(b["X"], b["g"], b["path_mask"], b["end"], b["extra"], b["below"])


# =============================================================================
# Agent
# =============================================================================
class DQNAgent:
    '''Drop-in agent for agent.run_macro_episode: holds the belief (reset_belief /
    observe), chooses macros (pass dqn_select as select_macro), and learns in update().

    Inputs for a state are built when its macro is chosen and cached, because by the
    time update() runs the belief has already moved on to the next state.
    Learning uses the Q-learning target (max over legal next macros) rather than
    SARSA's next macro: with replay, the stored next macro came from an older policy.'''

    def __init__(self, craft, grid, max_steps,
                 belief_init=belief_init_placeholder, belief_update=belief_update_placeholder,
                 gamma=None, seed=None, hidden=None, rounds=None):
        self.craft = craft
        self.max_steps = max_steps
        self.gamma = config.GAMMA if gamma is None else gamma
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
        self.belief_init, self.belief_update = belief_init, belief_update
        self.belief, self.n_observations = None, 0

        self.inputs = MacroInputs(craft, max_steps)
        self.net = QNet(grid.neighbors, hidden=hidden, rounds=rounds)
        self.target = QNet(grid.neighbors, hidden=self.net.arch["hidden"],
                           rounds=self.net.arch["rounds"])
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=config.DQN_LR)
        self.buffer = ReplayBuffer(config.DQN_BUFFER, grid.n_sites, self.inputs.n_turn,
                                   len(self.inputs.macros))
        # NEW ----------------------------------------------------------------------
        # Expert transitions live in their own buffer, so the agent's own experience never
        # overwrites them; every training batch mixes DQN_EXPERT_BATCH of them in (as in DQfD).
        self.expert_buffer = ReplayBuffer(config.DQN_EXPERT_BUFFER, grid.n_sites, self.inputs.n_turn,
                                          len(self.inputs.macros))
        # END NEW ----------------------------------------------------------------------
        self.training = True                     # False: greedy, no exploration
        self.decisions = 0                       # macros the agent itself chose while training (drives epsilon)
        self.n_stored = 0                        # transitions stored (drives the training cadence)
        # NEW (expert fade-out) ------------------------------------------------------------
        self.acting = False                      # True once the agent has stored a transition of its own
        self.finetune_steps = 0                  # training steps since then (drives the expert fade-out)
        # END NEW -----------------------------------------------------------------------------
        self.train_steps = 0
        self.eps_start, self.eps_end = config.DQN_EPS_START, config.DQN_EPS_END
        self.eps_decay = config.DQN_EPS_DECAY    # e.g. lower eps_start and reset decisions after expert training
        self.losses = deque(maxlen=200)
        self._cache = {}

    # ---- belief (same interface as SarsaAgent) ----------------------------------
    def reset_belief(self):
        self.belief = self.belief_init()
        self.n_observations = 0
        self._cache.clear()

    def observe(self, obs):
        if obs is None:
            return
        self.belief = self.belief_update(self.belief, obs)
        self.n_observations += 1

    # ---- acting -------------------------------------------------------------------
    def epsilon(self):
        frac = min(self.decisions / self.eps_decay, 1.0)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def cache_inputs(self, s, legal, expert=False):
        '''build s's inputs now (the belief will have moved on by update time) and keep them'''
        f = self.inputs.build(s, self.belief, legal)
        f["expert"] = expert
        self._cache[s] = f
        return f

    def q_values(self, s, legal):
        '''Q for every legal macro in s, as {macro: value} (builds and caches s's inputs)'''
        f = self.cache_inputs(s, legal)
        with torch.no_grad():
            q = _q(self.net, _to_batch(f))[0].numpy()
        return {m: float(q[self.inputs.index[m]]) for m in legal}, f

    def explore(self, legal):
        '''Structured exploration: pick a macro type with config.DQN_EXPLORE_MIX weights
        (renormalized over the types that are legal), then a uniform macro of that type.
        Uniform over all macros would try LAND 1 time in 102.'''
        groups = {}
        for m in legal:
            groups.setdefault(m.type, []).append(m)
        types = list(groups)
        w = np.array([config.DQN_EXPLORE_MIX[t.name] for t in types], dtype=float)
        t = types[int(self.rng.choice(len(types), p=w / w.sum()))]
        return groups[t][int(self.rng.integers(len(groups[t])))]

    def select(self, s, legal):
        qs, _ = self.q_values(s, legal)
        if self.training:
            explore = self.rng.random() < self.epsilon()
            self.decisions += 1
            if explore:
                return self.explore(legal)
        best = max(qs.values())
        ties = [m for m, v in qs.items() if v == best]
        return ties[int(self.rng.integers(len(ties)))]

    # ---- learning -----------------------------------------------------------------
    def update(self, s, m, r, s2, m2, terminal, discount=None):
        '''store the macro transition, train, and return (td_error, loss) for logging'''
        discount = self.gamma if discount is None else discount
        # NEW ----------------------------------------------------------------------
        r = r * config.DQN_REWARD_SCALE           # learn in scaled units (+-1000 -> +-1); Q is in these units
        # END NEW ----------------------------------------------------------------------
        f = self._cache.pop(s)
        f2 = None if terminal else self._cache[s2]
        # NEW ----------------------------------------------------------------------
        # was: self.buffer.add(f, self.inputs.index[m], r, discount, f2, terminal, expert=f["expert"])
        buffer = self.expert_buffer if f["expert"] else self.buffer    # expert transitions go to their own buffer
        self.acting = self.acting or not f["expert"]                    # NEW (expert fade-out)
        buffer.add(f, self.inputs.index[m], r, discount, f2, terminal, expert=f["expert"])
        # END NEW ----------------------------------------------------------------------
        self.n_stored += 1

        with torch.no_grad():                    # this transition's TD error, for the episode log
            q_sa = _q(self.net, _to_batch(f))[0, self.inputs.index[m]].item()
            q_next = 0.0
            if f2 is not None:
                q2 = _q(self.target, _to_batch(f2))[0].masked_fill(~torch.as_tensor(f2["legal"]), -1e9)
                q_next = q2.max().item()
        td = r + discount * q_next - q_sa

        loss = 0.0
        # NEW ----------------------------------------------------------------------
        # was: if (self.buffer.size >= config.DQN_WARMUP
        if (self.buffer.size + self.expert_buffer.size >= config.DQN_WARMUP     # warmup counts both buffers
                and self.n_stored % config.DQN_TRAIN_EVERY == 0):
        # END NEW ----------------------------------------------------------------------
            loss = self.train_step()
        return td, loss

    # NEW ----------------------------------------------------------------------
    # NEW (expert fade-out) ----------------------------------------------------------------
    def expert_weight(self):
        '''1 while learning from the expert; once the agent acts for itself, falls linearly to 0
        over DQN_EXPERT_FADE_STEPS training steps (None or 0 = never fade). Scales both the
        expert's share of each batch and the margin loss.'''
        fade = config.DQN_EXPERT_FADE_STEPS
        if not fade:
            return 1.0
        return max(0.0, 1.0 - self.finetune_steps / fade)
    # END NEW -------------------------------------------------------------------------------

    def sample_batch(self):
        '''DQN_BATCH transitions: DQN_EXPERT_BATCH x expert_weight() from the expert buffer (when it
        has any) and the rest from the agent's own buffer; all from the expert buffer while the
        own buffer is empty.'''
        n_exp = (int(round(min(config.DQN_EXPERT_BATCH, config.DQN_BATCH) * self.expert_weight()))
                 if self.expert_buffer.size else 0)
        if self.buffer.size == 0:
            n_exp = config.DQN_BATCH
        n_own = config.DQN_BATCH - n_exp
        if n_exp == 0:
            return self.buffer.sample(n_own, self.rng)
        if n_own == 0:
            return self.expert_buffer.sample(n_exp, self.rng)
        return _cat(self.buffer.sample(n_own, self.rng), self.expert_buffer.sample(n_exp, self.rng))
    # END NEW ----------------------------------------------------------------------

    def train_step(self):
        '''one gradient step: Huber TD loss on the batch, plus, for transitions an expert
        chose, the large-margin loss  max_m [Q(s, m) + margin * (m != m_expert)] - Q(s, m_expert)
        which pushes the expert's macro above every other by at least the margin.'''
        # NEW ----------------------------------------------------------------------
        # was: b, a, r, discount, b2, done, expert = self.buffer.sample(config.DQN_BATCH, self.rng)
        b, a, r, discount, b2, done, expert = self.sample_batch()   # mixes in expert transitions
        # END NEW ----------------------------------------------------------------------
        q_all = _q(self.net, b)
        q_sa = q_all.gather(1, a[:, None]).squeeze(1)
        with torch.no_grad():
            q2 = _q(self.target, b2).masked_fill(~b2["legal"], -1e9).max(dim=1).values
            target = r + discount * torch.where(done, torch.zeros_like(q2), q2)
        loss = F.smooth_l1_loss(q_sa, target)
        if expert.any():
            # NEW ----------------------------------------------------------------------
            # was: margin = torch.full_like(q_all, config.DQN_MARGIN)
            margin = torch.full_like(q_all, config.DQN_MARGIN * config.DQN_REWARD_SCALE)   # margin is in reward units, so scale it too
            # END NEW ----------------------------------------------------------------------
            margin.scatter_(1, a[:, None], 0.0)
            best = (q_all + margin).masked_fill(~b["legal"], -1e9).max(dim=1).values
            loss = loss + config.DQN_MARGIN_WEIGHT * self.expert_weight() * (best - q_sa)[expert].mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), config.DQN_GRAD_CLIP)
        self.opt.step()
        self.train_steps += 1
        if self.acting:                                  # NEW (expert fade-out)
            self.finetune_steps += 1
        # NEW (soft target updates) ---------------------------------------------------------
        # was: hard copy every DQN_TARGET_UPDATE steps (still used when DQN_TARGET_TAU is None)
        tau = config.DQN_TARGET_TAU
        if tau:
            with torch.no_grad():                # target <- tau * net + (1 - tau) * target, every step
                for pt, pn in zip(self.target.parameters(), self.net.parameters()):
                    pt.lerp_(pn, tau)
        elif self.train_steps % config.DQN_TARGET_UPDATE == 0:
            self.target.load_state_dict(self.net.state_dict())
        # END NEW -------------------------------------------------------------------------------
        self.losses.append(loss.item())
        return loss.item()


def dqn_select(agent, s, legal):
    '''select_macro for run_macro_episode: the network chooses (epsilon-greedy when training)'''
    return agent.select(s, legal)


def expert_select(expert):
    '''select_macro for run_macro_episode where `expert(agent, s, legal)` chooses, e.g.
    agent.FreeFlightETC(craft). The DQNAgent still caches the inputs so it learns from
    the expert's transitions, which are flagged for the imitation (margin) loss.'''
    def select(agent, s, legal):
        agent.cache_inputs(s, legal, expert=True)
        return expert(agent, s, legal)
    return select


# =============================================================================
# Training and evaluation
# =============================================================================
def train_dqn(agent, craft, asteroids, n_episodes, max_steps=None, shaping=None,
              select_macro=dqn_select, checkpoint_path=None, checkpoint_every=None,
              log_every=None):
    '''Trains on `asteroids` in turn, with `select_macro` choosing the macros:
    dqn_select (default, the network) or expert_select(expert). Optionally saves a
    checkpoint every `checkpoint_every` episodes. Returns run_macro_episode's stats.'''
    max_steps = agent.max_steps if max_steps is None else max_steps
    agent.training = True
    history = []
    for ep in range(n_episodes):
        stats = run_macro_episode(agent, craft, asteroids[ep % len(asteroids)],
                                  select_macro=select_macro, max_steps=max_steps,
                                  learn=True, shaping=shaping)
        stats["epsilon"] = agent.epsilon()
        stats["expert_weight"] = agent.expert_weight()          # NEW (expert fade-out)
        history.append(stats)
        if log_every and (ep + 1) % log_every == 0:
            recent = history[-log_every:]
            print(f"episode {ep + 1}: reward {np.mean([h['total_reward'] for h in recent]):8.1f}  "
                  f"eps {agent.epsilon():.2f}  loss {np.mean(agent.losses) if agent.losses else float('nan'):.3f}")
        if checkpoint_path and checkpoint_every and (ep + 1) % checkpoint_every == 0:
            save_checkpoint(agent, checkpoint_path, episodes=ep + 1)
    return history


def train_from_expert(agent, craft, asteroids, expert, n_episodes, max_steps=None,
                      shaping=None, log_every=None):
    '''Learning from demonstrations: the expert flies every macro while the network
    learns from those transitions (TD loss) and is pushed toward the expert's choices
    (margin loss). Epsilon doesn't advance, since the agent made no choices; before
    fine-tuning with train_dqn, lower agent.eps_start (e.g. 0.2).'''
    return train_dqn(agent, craft, asteroids, n_episodes, max_steps, shaping,
                     select_macro=expert_select(expert), log_every=log_every)


def evaluate_dqn(agent, craft, asteroids, max_steps=None):
    '''Greedy, no learning, one episode per asteroid.'''
    max_steps = agent.max_steps if max_steps is None else max_steps
    was_training, agent.training = agent.training, False
    try:
        return [run_macro_episode(agent, craft, a, select_macro=dqn_select,
                                  max_steps=max_steps, learn=False) for a in asteroids]
    finally:
        agent.training = was_training


# =============================================================================
# Checkpoints
# =============================================================================
def _config_snapshot():
    snap = {}
    for key in CONFIG_KEYS:
        v = getattr(config, key)
        snap[key] = list(v) if isinstance(v, tuple) else v
    return snap


def save_checkpoint(agent, path, **extra):
    '''Everything needed to rebuild the network and resume training: weights, target
    weights, optimizer state, the exploration schedule and counters, plus `extra`
    (main.train_policy stores the episodes done and its run settings there).
    Not saved: the replay buffer (hundreds of MB; a resumed run refills it, training
    again after DQN_WARMUP decisions) and the random-number states.'''
    torch.save({
        "format": 1,
        "arch": agent.net.arch,
        "model": agent.net.state_dict(),
        "target": agent.target.state_dict(),
        "optimizer": agent.opt.state_dict(),
        "features": {"site": list(SITE_FEATURES), "global": list(GLOBAL_FEATURES),
                     "turn": list(TURN_FEATURES)},
        "config": _config_snapshot(),
        "counters": {"decisions": agent.decisions, "train_steps": agent.train_steps,
                     "n_stored": agent.n_stored, "eps_start": agent.eps_start,
                     "eps_end": agent.eps_end, "eps_decay": agent.eps_decay,
                     "acting": agent.acting, "finetune_steps": agent.finetune_steps},
        "extra": extra,
    }, path)
    # NEW (expert fade-out): the expert buffer is saved beside the checkpoint, so a resumed run
    # keeps learning from the expert while it fades out (the agent's own buffer is not saved)
    if agent.expert_buffer.size:
        np.savez_compressed(_expert_path(path), **agent.expert_buffer.state())


def _expert_path(path):
    return (path[:-3] if path.endswith(".pt") else path) + "_expert.npz"


def load_checkpoint(path, craft, grid, max_steps, belief_init=belief_init_placeholder,
                    belief_update=belief_update_placeholder, strict_config=False, seed=None):
    '''Rebuilds a DQNAgent from a checkpoint. Fails if the feature definitions differ
    (the weights would be meaningless). Config differences are reported, and raise
    if strict_config; turn and coast settings may change freely (the turn head is shared).'''
    ckpt = torch.load(path, weights_only=True)
    saved = ckpt["features"]
    current = {"site": list(SITE_FEATURES), "global": list(GLOBAL_FEATURES), "turn": list(TURN_FEATURES)}
    if saved != current:
        raise ValueError(f"checkpoint features {saved} do not match this code's {current}")
    now = _config_snapshot()
    diffs = {k: (ckpt["config"][k], now[k]) for k in now        # keys an older checkpoint lacks are skipped
             if k in ckpt["config"] and ckpt["config"][k] != now[k]}
    harmless = {"TURN_STEP_DEG", "TURN_MAX_DEG", "COAST_STEPS"}
    serious = {k: v for k, v in diffs.items() if k not in harmless}
    if serious:
        msg = "config differs from the checkpoint (saved, now): " + str(serious)
        if strict_config:
            raise ValueError(msg)
        print("warning:", msg)

    arch = ckpt["arch"]
    agent = DQNAgent(craft, grid, max_steps, belief_init, belief_update, seed=seed,
                     hidden=arch["hidden"], rounds=arch["rounds"])
    agent.net.load_state_dict(ckpt["model"])
    agent.target.load_state_dict(ckpt["target"])
    agent.opt.load_state_dict(ckpt["optimizer"])
    counters = ckpt["counters"]
    agent.decisions = counters["decisions"]
    agent.train_steps = counters["train_steps"]
    agent.n_stored = counters.get("n_stored", 0)              # older checkpoints lack these
    agent.eps_start = counters.get("eps_start", agent.eps_start)
    agent.eps_end = counters.get("eps_end", agent.eps_end)
    agent.eps_decay = counters.get("eps_decay", agent.eps_decay)
    # NEW (expert fade-out / learning rate) --------------------------------------------------
    agent.acting = counters.get("acting", agent.decisions > 0)
    agent.finetune_steps = counters.get("finetune_steps", 0)
    if os.path.exists(_expert_path(path)):
        with np.load(_expert_path(path)) as d:
            agent.expert_buffer.load_state(d)
    for g in agent.opt.param_groups:             # follow config.DQN_LR, not the saved learning rate
        g["lr"] = config.DQN_LR
    # END NEW ---------------------------------------------------------------------------------
    agent.checkpoint_extra = ckpt.get("extra", {})
    return agent
