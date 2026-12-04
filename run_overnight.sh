#!/usr/bin/env bash
# run_overnight.sh: for each fuel weight, train the DQN (VOI-expert warm start), then evaluate
# the DQN, the VOI expert, POMCPOW, the fixed-rule expert and the catalog ETC on the same
# held-out test asteroids. Results go to runs/fw<W>/ (checkpoints, CSVs, one log per step).
#
#   bash run_overnight.sh                          # fuel weights 1, 100, 500, back to back
#   FWS="500" EPISODES=200 bash run_overnight.sh   # override any setting below
#
# Stops at the first failed step and prints the end of its log.
set -u
PYTHON=${PYTHON:-python}
FWS=${FWS:-"1 100 500"}
EPISODES=${EPISODES:-2000}       # DQN episodes after the expert phase
EXPERT=${EXPERT:-150}            # VOI-expert episodes to warm-start the DQN
NEVAL=${NEVAL:-50}               # validation and test asteroids
EVAL_EVERY=${EVAL_EVERY:-250}    # DQN episodes between validation checks (and snapshots)
ETC_EPISODES=${ETC_EPISODES:-50} # catalog ETC training episodes (it is a fixed rule)

# ---- preflight: Python version and packages ----
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
  echo "ERROR: '$PYTHON' must be Python 3.10 or newer (found: $("$PYTHON" --version 2>&1))."
  echo "       Activate the right environment, or run: PYTHON=python3.11 bash run_overnight.sh"
  exit 1
fi
if ! "$PYTHON" -c 'import numpy, scipy, torch' 2>/tmp/run_overnight_import.err; then
  echo "ERROR: missing packages for '$PYTHON':"; cat /tmp/run_overnight_import.err
  echo "       Install with: $PYTHON -m pip install numpy scipy pandas matplotlib torch"
  exit 1
fi
[ -f main.py ] || { echo "ERROR: run this from the folder that contains main.py"; exit 1; }

step() {   # step <log file> <args for main.py...>
  local log=$1; shift
  if ! "$PYTHON" main.py "$@" > "$log" 2>&1; then
    echo "FAILED: $PYTHON main.py $*"
    echo "---- last lines of $log ----"; tail -20 "$log"
    exit 1
  fi
}

for FW in $FWS; do
  D=runs/fw$FW
  mkdir -p "$D"
  COMMON="--demo --fuel-weight $FW --n-eval $NEVAL"
  echo "=== FUEL_WEIGHT $FW started $(date)"
  step "$D/train.log" $COMMON --voi train --episodes "$EPISODES" --expert-episodes "$EXPERT" \
       --eval-every "$EVAL_EVERY" --checkpoint "$D/dqn.pt"
  echo "    DQN trained $(date)"
  step "$D/evaluate.log" $COMMON --voi evaluate --checkpoint "$D/dqn.pt" --compare-expert \
       --out "$D/dqn_and_voi_expert.csv"
  step "$D/pomcp.log" $COMMON pomcp --out "$D/pomcp.csv"
  echo "    POMCPOW done $(date)"
  step "$D/expert_fixed.log" $COMMON expert --out "$D/expert_fixed.csv"
  step "$D/etc_catalog.log" $COMMON etc --episodes "$ETC_EPISODES" --out "$D/etc_catalog.csv"
  echo "=== FUEL_WEIGHT $FW finished $(date)"
done
