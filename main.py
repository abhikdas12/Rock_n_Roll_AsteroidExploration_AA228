"""
main.py: run the explore-then-commit (ETC) baseline, train the DQN policy, or load
and evaluate a trained policy.

    python main.py [etc]             ETC baseline (catalog orbits), train + held-out report
    python main.py train             train the DQN (free flight), keep the best checkpoint
    python main.py evaluate          load a checkpoint, evaluate on the held-out asteroids
    python main.py pomcp             POMCPOW online planner on the held-out asteroids (no training)
    python main.py expert            the free-flight ETC expert on the held-out asteroids
    --voi                            the expert uses the VOI commit rule (all modes, incl. --compare-expert)
    --n-eval N                       number of held-out (and validation) asteroids
    --fuel-weight W                  override config.FUEL_WEIGHT for this run
    python main.py tune-pomcp        compare POMCPOW exploration constants on the validation asteroids

    --demo                           fill unset config values with demo values (test runs)
    python main.py --demo train --episodes 600 --expert-episodes 150 --shaping
    python main.py --demo evaluate --checkpoint qnet.pt --compare-expert
    python main.py --demo train --episodes 2000 --resume qnet_last.pt   # continue a run

Asteroid sets (all from --seed): training = seed, validation (picks the best
checkpoint during training) = seed + 1000, held-out test = seed + 1. The test set
is the same one the ETC mode reports on, so the numbers are directly comparable.

Below: what the ETC mode does.
What happens
    1. check that every config value ETC needs is set
    2. build the grid and orbit catalog once (they depend only on config)
    3. generate training and evaluation asteroids from different seeds
    4. train: ETC picks every action; SARSA learns Q of following ETC along the way
    5. evaluate: same ETC, learning off, on asteroids it has never seen
    6. print a summary, and optionally write one row per episode to a CSV

ETC is a fixed heuristic, so its results don't improve with training; step 4
only matters for the SARSA Q-values. The evaluation numbers are the ETC baseline.
"""

import argparse
import collections
import csv
import math

import numpy as np

import config

# Config values that must be set before ETC can run (None in config.py = not set yet).
REQUIRED = [
    "P_LAND_ON_TARGET",
    "INCLINATIONS_DEG", "RAANS_DEG", "N_TRACK_POINTS",
    "ORBIT_RADIUS", "LAND_DV", "TAKEOFF_DV", "DV_BUDGET", "RETURN_RESERVE",
    "TIME_COST", "FUEL_WEIGHT", "R_SUCCESS", "R_FAIL", "R_CRASH",
    "OBS_RADIUS", "OBS_SIGMA_NADIR", "OBS_SIGMA_EDGE",
    "ETC_COMMIT_DV",
    "N_TRAIN_ASTEROIDS", "N_EVAL_ASTEROIDS", "N_EPISODES",
]

# Placeholder values for a test run only; the real ones are team decisions for config.py.
DEMO = {
    "P_LAND_ON_TARGET": 0.8,
    "INCLINATIONS_DEG": (5, 175, 10),
    "RAANS_DEG": (0, 330, 30),
    "N_TRACK_POINTS": 72,
    "ORBIT_RADIUS": 1000.0,       # m
    "LAND_DV": 0.5,               # m/s
    "TAKEOFF_DV": 0.4,
    "DV_BUDGET": 3.0,
    "RETURN_RESERVE": 0.5,
    "TIME_COST": 0.1,
    "FUEL_WEIGHT": 10.0,
    "R_SUCCESS": 100.0,
    "R_FAIL": -50.0,
    "R_CRASH": -100.0,
    "OBS_RADIUS": 0.3,            # rad
    "OBS_SIGMA_NADIR": 0.3,       # latent units
    "OBS_SIGMA_EDGE": 1.0,
    "ETC_COMMIT_DV": 1.0,
    "N_TRAIN_ASTEROIDS": 20,
    "N_EVAL_ASTEROIDS": 20,
    "N_EPISODES": 40,
    "MAX_STEPS": 1500,            # long enough for a full free-flight ETC sweep (~1300 steps)
    "SHAPING_SCALE": 0.3,         # only used with --shaping
}


def apply_demo_values():
    for name, value in DEMO.items():
        if getattr(config, name) is None:
            setattr(config, name, value)
    if config.SAMPLE_VALUE["mid"] is None:
        config.SAMPLE_VALUE["mid"] = 0.5


CATALOG_ONLY = {"INCLINATIONS_DEG", "RAANS_DEG", "N_EPISODES"}   # not needed in free flight


def check_config(mode="etc", need_horizon=False):
    required = REQUIRED if mode == "etc" else [n for n in REQUIRED if n not in CATALOG_ONLY]
    if need_horizon:
        required = required + ["MAX_STEPS"]
    missing = [name for name in required if getattr(config, name) is None]
    if config.SAMPLE_VALUE.get("mid") is None:
        missing.append('SAMPLE_VALUE["mid"]')
    if missing:
        raise SystemExit("These config.py values are not set yet:\n  " + "\n  ".join(missing)
                         + "\nSet them in config.py, or run `python main.py --demo` for a test run.")
    if config.OBS_SPACE != "latent":
        raise SystemExit('The Gaussian belief needs config.OBS_SPACE = "latent".')
    if config.N_TRACK_POINTS % 2:
        raise SystemExit("config.N_TRACK_POINTS must be even (ETC changes planes at the nodes).")


def episode_row(phase, i, asteroid, stats):
    '''One flat record per episode for the summary and the CSV.'''
    s = stats["final_state"]
    landed = any(e in ("land", "crash", "out_of_canisters") for e in stats["events"])
    return {
        "phase": phase,
        "episode": i,
        "outcome": stats["outcome"],
        "success": stats["outcome"] == "end_mission" and s.sufficient,
        "total_reward": stats["total_reward"],
        "steps": stats["steps"],
        "dv_used": s.dv_used,
        "sample_value": s.sample_value,
        "commit_reason": stats["commit_reason"],
        "coverage_at_commit": stats["coverage_at_commit"],
        "dv_left_at_commit": stats["dv_left_at_commit"],
        "target_site": stats["target_site"],
        "target_true_q": asteroid.q[stats["target_site"]] if stats["target_site"] is not None else np.nan,
        "touchdown_true_q": asteroid.q[s.site] if landed else np.nan,
        "n_observations": stats["n_observations"],
    }


def summarize(rows, title):
    n = len(rows)
    print(f"\n{title} ({n} episodes)")
    print(f"  success rate        {np.mean([r['success'] for r in rows]):.2f}")
    print(f"  outcomes            {dict(collections.Counter(r['outcome'] for r in rows))}")
    print(f"  commit reasons      {dict(collections.Counter(r['commit_reason'] for r in rows))}")
    print(f"  mean total reward   {np.mean([r['total_reward'] for r in rows]):.1f}")
    print(f"  mean delta-v used   {np.mean([r['dv_used'] for r in rows]):.3f}")
    print(f"  mean coverage       {np.nanmean([r['coverage_at_commit'] or np.nan for r in rows]):.2f}")
    print(f"  true q of target    {np.nanmean([r['target_true_q'] for r in rows]):.1f}  (100 = best)")
    print(f"  true q at touchdown {np.nanmean([r['touchdown_true_q'] for r in rows]):.1f}")


def belief_kwargs(grid, belief):
    '''belief_init / belief_update for an agent: "correlated", "independent" or "none"'''
    if belief == "none":
        return {}
    from belief import CorrelatedBelief, IndependentBelief, update_belief
    cls = CorrelatedBelief if belief == "correlated" else IndependentBelief
    return dict(belief_init=lambda: cls(grid), belief_update=update_belief)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {path}")


# ----------------------------------------------------------------------
# ETC baseline (catalog orbits)
# ----------------------------------------------------------------------
def run_etc(args):
    from agent import ExploreThenCommit, SarsaAgent, run_episode, train_etc
    from asteroid import build_grid, generate_asteroids
    from orbits import OrbitCatalog, Spacecraft

    # Built once: everything that depends only on the grid
    grid = build_grid()
    catalog = OrbitCatalog(grid)
    print(f"grid: {grid.n_sites} sites, orbits: {len(catalog)} "
          f"({catalog.n_inc} inclinations x {catalog.n_raan} RAANs), coverage {catalog.coverage():.2f}")

    # Held-out evaluation asteroids come from a different seed than the training ones
    train_asteroids = generate_asteroids(config.N_TRAIN_ASTEROIDS, seed=args.seed, grid=grid)
    eval_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=args.seed + 1, grid=grid)

    agent = SarsaAgent(seed=args.seed, **belief_kwargs(grid, args.belief))

    # Training: ETC acts, SARSA learns Q along the way
    train_craft = Spacecraft(catalog, seed=args.seed)
    etc = ExploreThenCommit(train_craft, neighbors=grid.neighbors)
    n_episodes = config.N_EPISODES if args.episodes is None else args.episodes
    history = train_etc(agent, train_craft, train_asteroids, etc, n_episodes=n_episodes)
    train_rows = [episode_row("train", i, train_asteroids[i % len(train_asteroids)], h)
                  for i, h in enumerate(history)]

    # Evaluation: learning off, unseen asteroids, separate sensor / landing randomness
    eval_craft = Spacecraft(catalog, seed=args.seed + 1)
    etc_eval = ExploreThenCommit(eval_craft, neighbors=grid.neighbors)
    horizon = max(config.MAX_STEPS or 0, etc_eval.step_budget)
    eval_rows = []
    for i, asteroid in enumerate(eval_asteroids):
        etc_eval.reset(agent)
        stats = run_episode(agent, eval_craft, asteroid, select_action=etc_eval,
                            max_steps=horizon, learn=False)
        stats.update(commit_reason=etc_eval.commit_reason,
                     coverage_at_commit=etc_eval.coverage_at_commit,
                     dv_left_at_commit=etc_eval.dv_left_at_commit,
                     target_site=etc_eval.target_site)
        eval_rows.append(episode_row("eval", i, asteroid, stats))

    print(f"\nbelief: {args.belief}" + ("   (demo config values)" if args.demo else ""))
    summarize(train_rows, "Training asteroids")
    summarize(eval_rows, "Held-out asteroids")

    if args.out:
        write_csv(train_rows + eval_rows, args.out)



# ----------------------------------------------------------------------
# DQN policy (free flight, macros)
# ----------------------------------------------------------------------
def macro_row(phase, i, stats):
    '''One flat record per macro episode.'''
    s, ev = stats["final_state"], stats["events"]
    landings = ev.count("land") + ev.count("crash") + ev.count("out_of_canisters")
    return {
        "phase": phase,
        "episode": i,
        "outcome": stats["outcome"],
        "success": stats["outcome"] in ("end_mission", "timeout") and s.sufficient,
        "total_reward": stats["total_reward"],
        "decisions": stats["decisions"],
        "steps": stats["steps"],
        "dv_used": s.dv_used,
        "sample_value": s.sample_value,
        "landings": landings,
        "ended_without_landing": landings == 0,
        "n_observations": stats["n_observations"],
    }


def summarize_macro(rows, title):
    print(f"\n{title} ({len(rows)} episodes)")
    print(f"  success rate          {np.mean([r['success'] for r in rows]):.2f}")
    print(f"  outcomes              {dict(collections.Counter(r['outcome'] for r in rows))}")
    print(f"  mean total reward     {np.mean([r['total_reward'] for r in rows]):.1f}")
    print(f"  landings per episode  {np.mean([r['landings'] for r in rows]):.2f}")
    print(f"  ended without landing {np.mean([r['ended_without_landing'] for r in rows]):.2f}")
    print(f"  mean delta-v used     {np.mean([r['dv_used'] for r in rows]):.3f}")
    print(f"  decisions / steps     {np.mean([r['decisions'] for r in rows]):.0f} / "
          f"{np.mean([r['steps'] for r in rows]):.0f}")


def train_policy(n_episodes, expert_episodes=0, belief="correlated", shaping=False,
                 checkpoint="qnet.pt", seed=config.SEED, max_steps=None,
                 eval_every=200, log_every=50, finetune_eps_start=0.2,
                 resume=None, snapshots=True):
    '''Set up everything and train the DQN policy:
      1. grid, free-flight spacecraft, training and validation asteroids, DQNAgent
         (or, with `resume`, the agent rebuilt from that checkpoint)
      2. optional: expert_episodes of learning from FreeFlightETC (expert_select);
         afterwards exploration restarts at finetune_eps_start instead of 1.0.
         Skipped when resuming (the checkpoint already includes it)
      3. DQN training (dqn_select) until n_episodes DQN episodes are done in total,
         counting those in a resumed checkpoint, in chunks of eval_every episodes;
         after each chunk, a greedy evaluation on the validation asteroids
      4. after each evaluation: the best by validation reward -> `checkpoint`, the
         latest -> <name>_last.pt, and (snapshots) a numbered copy -> <name>_ep<N>.pt
    To continue a run: resume=<name>_last.pt (or any snapshot) and a larger n_episodes.
    Returns (agent, history, best validation reward).'''
    from agent import FreeFlightETC, make_shaping
    from asteroid import build_grid, generate_asteroids
    from orbits import FreeSpacecraft
    from qnet import (DQNAgent, evaluate_dqn, load_checkpoint, save_checkpoint,
                      train_dqn, train_from_expert)

    horizon = config.MAX_STEPS if max_steps is None else max_steps
    grid = build_grid()
    craft = FreeSpacecraft(grid, seed=seed)
    val_craft = FreeSpacecraft(grid, seed=seed + 1000)
    train_asteroids = generate_asteroids(config.N_TRAIN_ASTEROIDS, seed=seed, grid=grid)
    val_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=seed + 1000, grid=grid)
    shaper = make_shaping(craft) if shaping else None
    base = checkpoint[:-3] if checkpoint.endswith(".pt") else checkpoint
    last_path = base + "_last.pt"
    run = {"seed": seed, "belief": belief, "shaping": bool(shaping)}

    history, best, done, expert_done = [], -math.inf, 0, 0
    if resume:
        agent = load_checkpoint(resume, craft, grid, horizon, seed=seed, **belief_kwargs(grid, belief))
        extra = agent.checkpoint_extra
        done = int(extra.get("episodes", 0))
        expert_done = int(extra.get("expert_episodes", 0))
        best = float(extra.get("best_val_reward", extra.get("val_reward", -math.inf)))
        changed = {k: (extra.get(k), v) for k, v in run.items() if k in extra and extra[k] != v}
        if changed:
            print("warning: resuming with different run settings (saved, now):", changed)
        if expert_episodes:
            print("note: --expert-episodes is ignored when resuming")
        expert_episodes = 0
        print(f"resumed {resume}: {done} DQN episodes and {expert_done} expert episodes done, "
              f"best validation reward {best:.1f}, epsilon {agent.epsilon():.2f}")
    else:
        agent = DQNAgent(craft, grid, horizon, seed=seed, **belief_kwargs(grid, belief))
    print(f"training: {len(train_asteroids)} asteroids, {len(val_asteroids)} validation, "
          f"horizon {horizon}, belief {belief}, shaping {'on' if shaper else 'off'}, "
          f"target {n_episodes} DQN episodes")

    def validate(label):
        nonlocal best
        rows = [macro_row("val", i, st) for i, st in
                enumerate(evaluate_dqn(agent, val_craft, val_asteroids, horizon))]
        score = float(np.mean([r["total_reward"] for r in rows]))
        succ = float(np.mean([r["success"] for r in rows]))
        tag = ""
        if score > best:
            best = score
            tag = "  (best, saved)"
        meta = dict(episodes=done, expert_episodes=expert_done, val_reward=score,
                    best_val_reward=best, **run)
        save_checkpoint(agent, last_path, **meta)
        if snapshots:
            save_checkpoint(agent, f"{base}_ep{done}.pt", **meta)
        if tag:
            save_checkpoint(agent, checkpoint, **meta)
        print(f"[{label}] validation: reward {score:.1f}, success {succ:.2f}, "
              f"epsilon {agent.epsilon():.2f}, expert weight {agent.expert_weight():.2f}{tag}")

    if expert_episodes:
        expert = FreeFlightETC(craft, seed=seed + 2)
        history += train_from_expert(agent, craft, train_asteroids, expert, expert_episodes,
                                     horizon, shaper, log_every=log_every)
        agent.eps_start, agent.decisions = finetune_eps_start, 0
        expert_done = expert_episodes
        validate(f"after {expert_episodes} expert episodes")

    while done < n_episodes:
        n = min(eval_every, n_episodes - done)
        offset = done % len(train_asteroids)
        order = train_asteroids[offset:] + train_asteroids[:offset]
        history += train_dqn(agent, craft, order, n, horizon, shaper, log_every=log_every)
        done += n
        validate(f"episode {done}")
    return agent, history, best


def evaluate_policy(checkpoint="qnet.pt", belief="correlated", seed=config.SEED,
                    max_steps=None, compare_expert=False, out=None):
    '''Load a trained policy and evaluate it greedily on the held-out test asteroids
    (seed + 1, the same set the ETC mode reports). Optionally also runs the free-flight
    expert on the same asteroids for comparison.'''
    from agent import FreeFlightETC, SarsaAgent, run_macro_episode
    from asteroid import build_grid, generate_asteroids
    from orbits import FreeSpacecraft
    from qnet import evaluate_dqn, load_checkpoint

    horizon = config.MAX_STEPS if max_steps is None else max_steps
    grid = build_grid()
    test_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=seed + 1, grid=grid)
    craft = FreeSpacecraft(grid, seed=seed + 1)
    agent = load_checkpoint(checkpoint, craft, grid, horizon, seed=seed, **belief_kwargs(grid, belief))
    rows = [macro_row("test", i, st) for i, st in
            enumerate(evaluate_dqn(agent, craft, test_asteroids, horizon))]
    summarize_macro(rows, f"DQN policy {checkpoint} on held-out asteroids")

    if compare_expert:
        ex_craft = FreeSpacecraft(grid, seed=seed + 1)
        ex_agent = SarsaAgent(seed=seed, **belief_kwargs(grid, belief))
        expert = FreeFlightETC(ex_craft, seed=seed + 2)
        ex_rows = [macro_row("expert", i, run_macro_episode(ex_agent, ex_craft, a, expert,
                                                            max_steps=horizon, learn=False))
                   for i, a in enumerate(test_asteroids)]
        summarize_macro(ex_rows, f"Free-flight ETC expert (VOI {'on' if expert.use_voi else 'off'}) "
                                 "on the same asteroids")
        rows += ex_rows
    if out:
        write_csv(rows, out)
    return rows


def evaluate_pomcp(belief="correlated", seed=config.SEED, max_steps=None, n_sims=None, c=None,
                   compare_expert=False, out=None):
    '''POMCPOW on the held-out test asteroids (seed + 1, the same set as the other modes).
    No training: it plans from the current belief at every decision.'''
    from agent import FreeFlightETC, SarsaAgent, run_macro_episode
    from asteroid import build_grid, generate_asteroids
    from orbits import FreeSpacecraft
    from pomcp import run_pomcp

    horizon = config.MAX_STEPS if max_steps is None else max_steps
    grid = build_grid()
    test_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=seed + 1, grid=grid)
    kwargs = {k: v for k, v in (("n_sims", n_sims), ("c", c)) if v is not None}
    stats = run_pomcp(grid, test_asteroids, horizon, belief=belief, seed=seed,
                      planner_kwargs=kwargs, verbose=True, craft_seed=seed + 1)   # same spacecraft seed as the experts
    rows = [macro_row("pomcp", i, st) for i, st in enumerate(stats)]
    summarize_macro(rows, "POMCPOW on held-out asteroids")
    print(f"  seconds per episode   {np.mean([st['seconds'] for st in stats]):.1f}")
    if compare_expert:
        ex_craft = FreeSpacecraft(grid, seed=seed + 1)
        ex_agent = SarsaAgent(seed=seed, **belief_kwargs(grid, belief))
        expert = FreeFlightETC(ex_craft, seed=seed + 2)
        ex_rows = [macro_row("expert", i, run_macro_episode(ex_agent, ex_craft, a, expert,
                                                            max_steps=horizon, learn=False))
                   for i, a in enumerate(test_asteroids)]
        summarize_macro(ex_rows, f"Free-flight ETC expert (VOI {'on' if expert.use_voi else 'off'}) "
                                 "on the same asteroids")
        rows += ex_rows
    if out:
        write_csv(rows, out)
    return rows


def tune_pomcp(c_values, seed=config.SEED, max_steps=None, n_sims=None):
    '''Compare POMCPOW exploration constants on the validation asteroids (seed + 1000),
    with the same asteroids and seeds for every value; pick the best, then report it
    on the test asteroids with the pomcp mode.'''
    from asteroid import build_grid, generate_asteroids
    from pomcp import tune_c
    horizon = config.MAX_STEPS if max_steps is None else max_steps
    grid = build_grid()
    val_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=seed + 1000, grid=grid)
    print(f"tuning c on {len(val_asteroids)} validation asteroids, "
          f"{n_sims or config.POMCP_SIMS} simulations per decision")
    results = tune_c(grid, val_asteroids, horizon, c_values, seed=seed, n_sims=n_sims)
    best = max(results, key=lambda c: results[c][0])
    print(f"best c = {best} (set POMCP_C in config.py)")
    return results


# NEW (merged from the ETC version: the expert on its own) -------------------------
def evaluate_expert(belief="correlated", seed=config.SEED, max_steps=None, out=None):
    '''FreeFlightETC on the held-out test asteroids (seed + 1), learning off. A fixed rule,
    so no training. With config.ETC_USE_VOI (main.py --voi) it uses the VOI commit rule.'''
    from agent import FreeFlightETC, SarsaAgent, run_macro_episode
    from asteroid import build_grid, generate_asteroids
    from orbits import FreeSpacecraft

    horizon = config.MAX_STEPS if max_steps is None else max_steps
    grid = build_grid()
    test_asteroids = generate_asteroids(config.N_EVAL_ASTEROIDS, seed=seed + 1, grid=grid)
    agent = SarsaAgent(seed=seed, **belief_kwargs(grid, belief))
    craft = FreeSpacecraft(grid, seed=seed + 1)
    expert = FreeFlightETC(craft, seed=seed + 2)
    rows, reasons = [], []
    for i, a in enumerate(test_asteroids):
        st = run_macro_episode(agent, craft, a, expert, max_steps=horizon, learn=False)
        row = macro_row("expert", i, st)
        row["commit_reason"] = expert.commit_reason
        row["touchdown_true_q"] = a.q[st["final_state"].site] if row["landings"] else np.nan
        rows.append(row)
    summarize_macro(rows, f"Free-flight ETC expert (VOI {'on' if expert.use_voi else 'off'}) on held-out asteroids")
    print(f"  commit reasons        {dict(collections.Counter(r['commit_reason'] for r in rows))}")
    print(f"  true q at touchdown   {np.nanmean([r['touchdown_true_q'] for r in rows]):.1f}  (last landing)")
    if out:
        write_csv(rows, out)
    return rows
# END NEW -------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="ETC baseline, DQN training, or DQN evaluation.")
    parser.add_argument("mode", nargs="?",
                        choices=["etc", "train", "evaluate", "pomcp", "tune-pomcp", "expert"], default="etc")
    parser.add_argument("--demo", action="store_true", help="fill unset config values with demo values")
    parser.add_argument("--belief", choices=["correlated", "independent", "none"], default="correlated")
    parser.add_argument("--episodes", type=int, default=None,
                        help="training episodes (default config.N_EPISODES)")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--out", default=None, help="CSV file for per-episode results")
    parser.add_argument("--max-steps", type=int, default=None, help="horizon (default config.MAX_STEPS)")
    parser.add_argument("--expert-episodes", type=int, default=0,
                        help="train: episodes of learning from the free-flight expert first")
    parser.add_argument("--shaping", action="store_true", help="train: belief-based reward shaping")
    parser.add_argument("--checkpoint", default="qnet.pt")
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--resume", default=None,
                        help="train: continue from this checkpoint (e.g. qnet_last.pt) up to --episodes in total")
    parser.add_argument("--no-snapshots", action="store_true",
                        help="train: don't keep a numbered checkpoint at every validation")
    parser.add_argument("--sims", type=int, default=None,
                        help="pomcp / tune-pomcp: simulations per decision (default config.POMCP_SIMS)")
    parser.add_argument("--c", type=float, default=None, help="pomcp: exploration constant (default config.POMCP_C)")
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.002, 0.005, 0.01, 0.02, 0.05, 0.2],
                        help="tune-pomcp: exploration constants to compare")
    parser.add_argument("--voi", action="store_true",
                        help="the free-flight expert uses the VOI commit rule (config.ETC_USE_VOI)")
    parser.add_argument("--fuel-weight", type=float, default=None,
                        help="override config.FUEL_WEIGHT for this run (penalty per m/s of delta-v)")
    parser.add_argument("--n-eval", type=int, default=None,
                        help="number of held-out / validation asteroids (default config.N_EVAL_ASTEROIDS)")
    parser.add_argument("--compare-expert", action="store_true",
                        help="evaluate: also run the free-flight expert on the test asteroids")
    args = parser.parse_args()

    # Config must be final BEFORE importing the other modules: some of their
    # default arguments (e.g. ExploreThenCommit's commit_dv) are read at import time.
    if args.demo:
        apply_demo_values()
    if args.voi:
        config.ETC_USE_VOI = True
    if args.n_eval is not None:
        config.N_EVAL_ASTEROIDS = args.n_eval
    if args.fuel_weight is not None:
        config.FUEL_WEIGHT = args.fuel_weight
    print(f"FUEL_WEIGHT {config.FUEL_WEIGHT}, N_EVAL_ASTEROIDS {config.N_EVAL_ASTEROIDS}, "
          f"N_TRAIN_ASTEROIDS {config.N_TRAIN_ASTEROIDS}, MAX_STEPS {config.MAX_STEPS}, "
          f"expert VOI {'on' if config.ETC_USE_VOI else 'off'}", flush=True)
    check_config(args.mode, need_horizon=args.mode != "etc" and args.max_steps is None)

    if args.mode == "etc":
        run_etc(args)
    elif args.mode == "train":
        n = config.N_EPISODES if args.episodes is None else args.episodes
        train_policy(n, expert_episodes=args.expert_episodes, belief=args.belief,
                     shaping=args.shaping, checkpoint=args.checkpoint, seed=args.seed,
                     max_steps=args.max_steps, eval_every=args.eval_every,
                     resume=args.resume, snapshots=not args.no_snapshots)
    elif args.mode == "evaluate":
        evaluate_policy(args.checkpoint, belief=args.belief, seed=args.seed,
                        max_steps=args.max_steps, compare_expert=args.compare_expert,
                        out=args.out)
    elif args.mode == "expert":
        evaluate_expert(belief=args.belief, seed=args.seed, max_steps=args.max_steps, out=args.out)
    elif args.mode == "pomcp":
        evaluate_pomcp(belief=args.belief, seed=args.seed, max_steps=args.max_steps,
                       n_sims=args.sims, c=args.c, compare_expert=args.compare_expert, out=args.out)
    else:
        tune_pomcp(args.c_values, seed=args.seed, max_steps=args.max_steps, n_sims=args.sims)


if __name__ == "__main__":
    main()
