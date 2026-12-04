# ------------------------------------
# Asteroid generation, for asteroid.py
# ------------------------------------
N_SITES = 300                 # number of Fibonacci-sphere sites; avg neighbor spacing ~0.2 rad

CORRELATION_LENGTH = 0.3      # rad, how far out the sites are correlated (bigger -> bigger patches)
CORRELATION_STRENGTH = 0.6    # 0 = each site independent, 1 = totally smooth

# Outcome probabilities at anchor quality values:
# (quality, (P(good), P(mid), P(bad))); piecewise-linear in between
OUTCOME_ANCHORS = [
    (0,   (0.01, 0.04, 0.95)),
    (50,  (0.15, 0.70, 0.15)),
    (100, (0.95, 0.04, 0.01)),
]
OUTCOMES = ("good", "mid", "bad")   # column order of Asteroid.probs

CHOLESKY_NONZERO = 1e-9        # added to K's diagonal so Cholesky succeeds (was hard-coded twice)

# -----------------------------------
# Landing and sampling, for orbits.py
# -----------------------------------
N_LANDING_NEIGHBORS = 6       # k in nearest_neighbors(D, k): sites a landing can disperse onto
P_LAND_ON_TARGET = None       # TODO: prob. of touching down on the targeted site (else a uniform neighbor)
N_CANISTERS = 3               # sampling attempts allowed (from proposal)

SAMPLE_VALUE = {              # sample collected per landing outcome
    "good": 1.0,              # full sample
    "mid": None,              # TODO: partial sample amount
    "bad": 0.0,               # crash, nothing collected
}
# NEW ----------------------------------------------------------------------
# was: SAMPLE_THRESHOLD = 0.5
SAMPLE_THRESHOLD = 1.0        # accumulated sample needed for mission success: one good landing, or two mid landings
# END NEW ----------------------------------------------------------------------

# ----------------------
# Orbits, for orbits.py
# ----------------------
INCLINATIONS_DEG = None       # TODO: e.g. (min, max, step) of the inclination grid
RAANS_DEG = None              # TODO: e.g. (min, max, step) of the RAAN grid
N_TRACK_POINTS = None         # TODO: points per orbit; need >= ~32 (2*pi / 0.2 rad) so tracks don't skip sites
ORBIT_STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # legal (d_inclination_idx, d_raan_idx) moves

# -----------------------
# Delta-v, for orbits.py
# -----------------------
MU_BENNU = 4.89               # Bennu's gravitational parameter, mu = G * M, in m^3/s^2 (approximate)
ORBIT_RADIUS = None           # TODO: orbit radius about the asteroid's center, m (orbital speed = sqrt(MU_BENNU / r))
LAND_DV = None
TAKEOFF_DV = None
DV_BUDGET = None
RETURN_RESERVE = None         # delta-v set aside for the trip home (11/10 notes)

# ----------------------------------------------
# Rewards, for agent.reward (higher is better)
# ----------------------------------------------
TIME_COST = 0.0               # TODO: penalty per time step (positive number, subtracted)
FUEL_WEIGHT = 500.0           # TODO: penalty per unit delta-v (positive number, subtracted)
R_SUCCESS = 1000              # large positive, END_MISSION with a sufficient sample
R_FAIL = -500                 # negative, mission ends without a sufficient sample
R_CRASH = -1000               # large negative, crash on landing

# ------------------------------------------
# Observations, for asteroid.Asteroid.observe
# ------------------------------------------
OBS_SPACE = "latent"          # where the Gaussian noise is added:
                              #   "latent":  on f, where q = 100 * Phi(f) (no clipping; exact Kalman/GP updates)
                              #   "quality": on q directly, 0-100 scale (readings can fall outside 0-100)
OBS_RADIUS = None             # TODO: field-of-view radius, rad on the unit sphere (~0.2 -> ~3 sites, ~0.4 -> ~12)
OBS_SIGMA_NADIR = None        # TODO: noise std directly below the spacecraft (units of OBS_SPACE)
OBS_SIGMA_EDGE = None         # TODO: noise std at the edge of the field of view; linear in between

# ---------------------
# Belief, for belief.py
# ---------------------
BELIEF_QUAD_POINTS = 32       # Gauss-Hermite points for expectations over a site's latent marginal

# --------------------
# Agent, for agent.py
# --------------------
# NEW ----------------------------------------------------------------------
# was: GAMMA = 0.999
GAMMA = 1.0                   # no discounting: delta-v is the only cost of taking longer (0.999 made a 1,300-step
                              # sweep worth 0.27 of landing now, so the DQN learned to skip mapping). Safe because
                              # MAX_STEPS ends every episode and END_WHEN_SUFFICIENT removes coasting after a sample.
# END NEW ----------------------------------------------------------------------
ALPHA_INIT = 0.1
ALPHA_DECAY = 0.05
UCB_C = 1.0                   # placeholder until an exploration method is chosen
ETC_COMMIT_DV = None          # TODO: explore-then-commit stops mapping once usable delta-v left <= this
ETC_FREE_SWEEP_DEG = 10       # free-flight ETC: plane rotation per lap, deg (multiple of TURN_STEP_DEG)
# NEW (merged from the ETC version: VOI commit rule for FreeFlightETC) --------------
ETC_USE_VOI = False                    # True: FreeFlightETC also commits once more mapping isn't worth its
                                       # delta-v (main.py --voi); False: the plain sweep
VOI_LOOKAHEAD_LAPS = (0.5, 1.0, 2.0)   # exploration laps to price; keep exploring if any is worth it
VOI_SAMPLES = 64                       # Monte Carlo samples of future readings per VOI estimate
VOI_MARGIN = 0.0                       # keep exploring only if VOI - cost > this (reward units)
# END NEW ---------------------------------------------------------------------------
REPRESENTATION = "tabular"    # "tabular" or "poly"
FUEL_BIN = None               # TODO: bin width for discretizing fuel in encode_state

# -------------------------------------------------
# Reward shaping, for agent.py (training only)
# -------------------------------------------------
SHAPING_SCALE = None          # None = off. Belief-based potential-based shaping (textbook eq. 17.15):
                              # beta = SHAPING_SCALE * max_i [expected landing utility_i - FUEL_WEIGHT * dv to reach i]
                              # 0 < scale <= 1; ~0.2-0.5 is a sensible start

# -----------------------------------------------------------
# Free flight and macro-actions, for the RL agent (orbits.py, agent.py)
# -----------------------------------------------------------
# The RL agent flies free orbits (any plane through its current position), not the
# catalog. One time step moves 360 / N_TRACK_POINTS deg along the orbit (5 deg at 72).
TURN_STEP_DEG = 5             # heading-change increment, deg
TURN_MAX_DEG = 60             # largest heading change in one burn, deg, either side of straight ahead
COAST_STEPS = (1, 6, 18, 36)  # coast lengths after a turn, in time steps (5, 30, 90, 180 deg at 72 points)
# NEW ----------------------------------------------------------------------
END_WHEN_SUFFICIENT = True    # once the sample is sufficient, END_MISSION is the only legal macro
                              # (no coasting to the horizon, no extra landings); False = free choice
# END NEW ----------------------------------------------------------------------

# ----------------------------------------
# Q-network (DQN over macros), for qnet.py
# ----------------------------------------
DQN_HIDDEN = 64               # size of each site's embedding
DQN_ROUNDS = 3                # message-passing rounds (~0.2 rad per round on the 300-site grid)
                                    # message-passing essentially averages the data around particular sites when building the 
                                    # neural network of the DQN, such that knowledge influence between sites is captured in the
                                    # way the neural net learns to score the Q-function (good sites around good is good, but bad sites around good is risky)
DQN_LR = 1e-4                 # Adam learning rate (was 3e-4; slower, for stability after pretraining)
DQN_BATCH = 64                # transitions per training step
DQN_BUFFER = 20000            # replay buffer capacity, in decisions
# NEW ----------------------------------------------------------------------
DQN_EXPERT_BUFFER = 10000     # separate, never-overwritten buffer for expert transitions (150 expert episodes ~ 6,500)
DQN_EXPERT_BATCH = 16         # of the DQN_BATCH transitions per training step, this many come from the expert buffer
DQN_EXPERT_FADE_STEPS = 3000  # once the agent acts for itself, the expert's batch share and margin loss fade
                              # linearly to 0 over this many training steps (~600 episodes); None = no fade
# END NEW ----------------------------------------------------------------------
DQN_WARMUP = 500              # decisions collected before training starts
DQN_TRAIN_EVERY = 4           # one training step every this many decisions (DQN standard)
DQN_TARGET_UPDATE = 500       # training steps between hard target-network refreshes (only if DQN_TARGET_TAU is None)
DQN_TARGET_TAU = 0.005        # soft target updates: each training step the target network moves this fraction
                              # toward the main network (~200 steps of lag); None = hard refreshes instead
DQN_GRAD_CLIP = 10.0          # max gradient norm
DQN_EPS_START = 1.0           # epsilon-greedy exploration: start ...
DQN_EPS_END = 0.05            # ... end ...
DQN_EPS_DECAY = 20000         # ... reached linearly after this many decisions
DQN_EXPLORE_MIX = {           # when exploring, the chance of each macro type (renormalized over legal ones)
    "TURN_COAST": 0.8,
    "LAND_AND_SAMPLE": 0.1,
    "END_MISSION": 0.1,
}
DQN_MARGIN = 5.0              # imitation margin, in reward units: expert macro must beat others by this
DQN_MARGIN_WEIGHT = 1.0       # weight of the margin loss relative to the TD loss
# NEW ----------------------------------------------------------------------
DQN_REWARD_SCALE = 1e-3       # rewards are multiplied by this before the network learns them
                              # (+-1000 -> +-1, the scale the inputs are on); Q-values are in scaled units.
                              # Scaling every reward by one positive constant doesn't change the best policy.
# END NEW ----------------------------------------------------------------------

# ------------------------------------------
# POMCPOW online planner, for pomcp.py
# ------------------------------------------
POMCP_SIMS = 200              # simulations per decision
POMCP_DEPTH = 3               # macros searched ahead before the leaf estimate
POMCP_C = 0.01                # UCB exploration, as a fraction of the reward range (R_SUCCESS - R_CRASH);
                              # tuned on 12 validation asteroids at 100 sims (0.002-0.5 tried); retune if rewards change
POMCP_TIME_LIMIT = None       # optional cap on seconds per decision (None = POMCP_SIMS only)
POMCP_K_ACTION = 2.0          # action progressive widening: a history node with N visits
POMCP_ALPHA_ACTION = 0.35     #   tries at most K_ACTION * N^ALPHA_ACTION macros (all 102 stay available)
POMCP_K_OBS = 2.0             # observation progressive widening: a macro node with N visits
POMCP_ALPHA_OBS = 0.25        #   keeps at most K_OBS * N^ALPHA_OBS observation branches
POMCP_VOI_LEAF = True         # leaf estimate also considers mapping h more steps before committing (VOI)
POMCP_VOI_STEPS = (36, 72, 144)  # leaf VOI lookaheads in time steps (0.5, 1, 2 laps of the expert's sweep,
                                 # like VOI_LOOKAHEAD_LAPS)
POMCP_VOI_SAMPLES = 16        # Monte Carlo samples of future readings per leaf VOI estimate
POMCP_ANALYTIC_LAND = True    # value LAND_AND_SAMPLE by its exact expectation (land, retry, dispersion)
                              # instead of sampled outcomes, which are too noisy (+-1000 per sample)

# ------------------------
# Experiment, for main.py
# ------------------------
SEED = 42
N_TRAIN_ASTEROIDS = 1000      # training asteroids; each is seen ~2x in a 2000-episode run (cheap to generate)
N_EVAL_ASTEROIDS = 50         # validation set and test set size each; s.e. ~ +-70 reward vs +-180 at 20
N_EPISODES = 2000             # DQN episodes (after the expert phase); catalog ETC uses --episodes instead
MAX_STEPS = 1500              # horizon; a full 180-deg expert sweep takes ~1350 steps