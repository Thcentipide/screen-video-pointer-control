#!/usr/bin/env bash
# Train every stage in order on this machine's GPUs, after prepare_data.sh. See docs/training.md.
#   SMOKE=1 bash tools/cloud/train_all.sh       # 30 steps of each stage: checks memory and prints throughput
#   bash tools/cloud/train_all.sh               # the real runs: eye, controller, dagger, bridge
#   STAGES="bridge" bash tools/cloud/train_all.sh   # chosen stages only (each needs the earlier ones' outputs)
#   DRY=1 GPUS=8 GPU_MEM_MB=81559 bash tools/cloud/train_all.sh   # print the commands and step counts only
# Real stages resume from runs/<run>/last.pt. Smoke tests always start fresh.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ -f .venv/bin/activate ]; then . .venv/bin/activate; fi   # Modal images have no venv

RUN=${RUN:-v1}
STAGES=${STAGES:-"eye controller dagger bridge"}

# How much each stage trains, in samples, whatever the number of GPUs. The batch is per GPU, so each stage's
# steps are its samples / (batch x GPUs). These are the default sizes (docs/training.md). Raise them with the
# environment variables to train longer.
EYE_SAMPLES=${EYE_SAMPLES:-500000}        # 4-frame clips (1 in 6 also played backwards), batch 32
CTL_WINDOWS=${CTL_WINDOWS:-12500}         # 24-tick windows (300k ticks), batch 16
DAGGER_WINDOWS=${DAGGER_WINDOWS:-12500}   # windows trained on over all DAgger rounds, batch 16
DAGGER_ROUNDS=${DAGGER_ROUNDS:-3}
DAGGER_EPISODES=${DAGGER_EPISODES:-256}   # simulator worlds rolled out per round, all GPUs together
BRIDGE_SAMPLES=${BRIDGE_SAMPLES:-300000}  # command samples, batch 16
EYE_BATCH=32; CTL_BATCH=16; BRIDGE_BATCH=16

COMMON=(--resume)
CTL=()
DAGGER=()
BRIDGE=()
if [ "${SMOKE:-0}" = "1" ]; then
  RUN="smoke"
  N=${SMOKE_STEPS:-30}
  COMMON=(--steps "$N" --log-every 5 --eval-every 1000000 --save-every $(( N - 1 )))
  CTL=(--eval-per-kind 2)
  DAGGER=(--rounds 1 --round-steps "$N" --episodes 16 --eval-per-kind 2)
  BRIDGE=(--smoke)
  echo "== diagnostic smoke test: $N steps per stage, no bridge validation"
elif [[ " $STAGES " == *" bridge "* ]] && [ "${DRY:-0}" != "1" ]; then
  python -I tools/train_bridge.py --run "${RUN}_bridge" --check-labels
fi
NG=${GPUS:-$(nvidia-smi -L | wc -l)}
W=${WORKERS:-$(( $(nproc) / NG - 2 ))}; [ "$W" -gt 10 ] && W=10; [ "$W" -lt 2 ] && W=2   # loader processes per GPU
MEM=${GPU_MEM_MB:-$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0)}   # no "| head": with pipefail, a cut pipe kills the script (exit 141)
if [ "$MEM" -ge 70000 ]; then CK="--no-ckpt"; else CK="--ckpt"; fi             # 80 GB cards skip checkpointing
steps() { local s=$(( ($1 + $2 * NG - 1) / ($2 * NG) )); [ "$s" -lt 1 ] && s=1; echo "$s"; }   # ceil(samples / (batch x GPUs))
if [ "${SMOKE:-0}" != "1" ]; then
  RS=$(steps "$DAGGER_WINDOWS" "$CTL_BATCH"); RS=$(( (RS + DAGGER_ROUNDS - 1) / DAGGER_ROUNDS ))
  EP=$(( (DAGGER_EPISODES + NG - 1) / NG ))
  EYE_STEPS=(--steps "$(steps "$EYE_SAMPLES" "$EYE_BATCH")")
  CTL_STEPS=(--steps "$(steps "$CTL_WINDOWS" "$CTL_BATCH")")
  DAGGER=(--rounds "$DAGGER_ROUNDS" --round-steps "$RS" --episodes "$EP")
  BRIDGE_STEPS=(--steps "$(steps "$BRIDGE_SAMPLES" "$BRIDGE_BATCH")")
  echo "== sizes: eye ${EYE_STEPS[1]} steps (${EYE_SAMPLES} clips), controller ${CTL_STEPS[1]} steps (${CTL_WINDOWS} windows)," \
       "dagger $DAGGER_ROUNDS x $RS steps + $EP worlds/GPU/round, bridge ${BRIDGE_STEPS[1]} steps (${BRIDGE_SAMPLES} samples)"
else
  EYE_STEPS=(); CTL_STEPS=(); BRIDGE_STEPS=()
fi
echo "== $NG GPUs, $W loader processes each, $CK, run name $RUN, stages: $STAGES"
mkdir -p runs
launch() {
  if [ "${DRY:-0}" = "1" ]; then echo "torchrun --standalone --nproc_per_node=$NG $*"; return; fi
  torchrun --standalone --nproc_per_node="$NG" "$@"
}

EYE=runs/${RUN}_eye/eye.pt
for s in $STAGES; do
  echo "== stage $s  ($(date))"
  case $s in
    eye)        launch tools/train_eye.py --run "${RUN}_eye" --batch "$EYE_BATCH" $CK --workers "$W" "${COMMON[@]}" "${EYE_STEPS[@]}" ;;
    controller) launch tools/train_controller.py imitate --run "${RUN}_ctl" --eye "$EYE" --batch "$CTL_BATCH" --workers "$W" \
                  "${COMMON[@]}" "${CTL_STEPS[@]}" "${CTL[@]}" ;;
    dagger)     launch tools/train_controller.py dagger --run "${RUN}_dagger" --eye "$EYE" \
                  --init "runs/${RUN}_ctl/controller.pt" --batch "$CTL_BATCH" --workers "$W" "${COMMON[@]}" "${DAGGER[@]}" ;;
    bridge)     launch tools/train_bridge.py --run "${RUN}_bridge" --eye "$EYE" \
                  --controller "runs/${RUN}_dagger/controller.pt" --batch "$BRIDGE_BATCH" $CK --workers "$W" \
                  "${COMMON[@]}" "${BRIDGE_STEPS[@]}" "${BRIDGE[@]}" ;;
    *) echo "unknown stage $s"; exit 1 ;;
  esac
done
echo "== done ($(date))"
