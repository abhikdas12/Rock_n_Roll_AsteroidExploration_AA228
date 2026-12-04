# CodeVersion_Combined_2026-12-01

Combines the DQN version (CodeVersion_DQN_Modified) and the ETC version
(CodeVersion_ETC_Modified) into one library, plus the work since.

## Files
config.py, asteroid.py, belief.py, orbits.py, agent.py, qnet.py, pomcp.py, main.py
checkpoints/dqn_last.pt          DQN after 100 VOI-expert episodes + 300 DQN episodes
checkpoints/dqn_last_expert.npz  its expert buffer (keep beside the .pt, same base name)

## Changes in this version
- Merged from the ETC version: VOI commit rule in FreeFlightETC (ETC_USE_VOI, VOI_* in
  config), landing_payoffs(), main.py `expert` mode, `--voi` and `--n-eval` flags.
  Not merged: its removal of the catalog ETC / DQN code, and its older multi-orbit take-off.
- pomcp.py (new): POMCPOW online planner; main.py `pomcp` and `tune-pomcp` modes. Leaf
  estimate includes VOI over the expert's sweep, retries after a partial sample, and
  landing dispersion; LAND_AND_SAMPLE valued by its exact expectation (POMCP_* in config).
- config.py: FUEL_WEIGHT = 500 (was 1.0): a full 180-deg sweep ~110, a landing 250.
- qnet.py: expert fade-out (DQN_EXPERT_FADE_STEPS = 3000), DQN_LR = 1e-4 (was 3e-4),
  soft target updates (DQN_TARGET_TAU = 0.005), expert buffer saved with every checkpoint.

## Resuming the checkpoint
Trained with: --demo values, FUEL_WEIGHT 500, seed 42, belief correlated, shaping off,
VOI expert (--voi), MAX_STEPS 1500 (demo). Validation at episode 300: success 0.65,
reward -194.7 (best so far). Resume to 600 DQN episodes in total:

    python main.py --demo --voi train --episodes 600 --checkpoint runs/dqn.pt \
        --resume checkpoints/dqn_last.pt --eval-every 100

The replay buffer of the agent's own experience is not saved, so training pauses for
DQN_WARMUP (500) decisions after resuming while it refills.

## Overnight comparison across fuel weights (added later the same day)
- main.py: `--fuel-weight W` overrides config.FUEL_WEIGHT for one run; every run prints its
  key settings on the first line of its log.
- qnet.py: checkpoints also record FUEL_WEIGHT (loading one trained at another value warns).
- config.py: SEED 42, N_TRAIN_ASTEROIDS 1000, N_EVAL_ASTEROIDS 50, N_EPISODES 2000, MAX_STEPS 1500.
- run_overnight.sh: for FUEL_WEIGHT 1, 100 and 500 in turn, trains the DQN (150 VOI-expert
  episodes, then 2000 DQN episodes) and evaluates the DQN, VOI expert, POMCPOW, fixed-rule
  expert and catalog ETC on the same 50 test asteroids. Results in runs/fw<W>/.

    bash run_overnight.sh

## Take-off accounting fix
- orbits.py: ending the mission from the surface now costs TAKEOFF_DV (RETURN_RESERVE covers
  the trip home from orbit), in both spacecraft; LAND is only legal if the take-off after it
  is affordable too. Free-flight policies were already charged (LAND_AND_SAMPLE always takes
  off), so their results are unchanged; only the catalog ETC changes.
- agent.py: the catalog ETC's route fuel limit also keeps the take-off in reserve.
