#!/usr/bin/env bash
set -u
cd /workspace/coursework
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
D=data/unified_1024_b40k
R=runs/baselines40k
O=results/baselines40k
Q=$R/queue.log
TOTAL_MIN=105
FINAL_RESERVE_MIN=4          # consolidated evaluation + plots
T0=$(date +%s)
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $Q; }
remaining_min() { echo $(( TOTAL_MIN - ( $(date +%s) - T0 ) / 60 )); }
budget() {  # min(nominal, remaining - final reserve)
  local r=$(( $(remaining_min) - FINAL_RESERVE_MIN )); [ $r -lt $1 ] && echo $r || echo $1; }
for m in encod bytecnn bilstm_attn byt5; do
  [ -e $R/$m/best.pt ] && { log "ABORT: $R/$m already has results; refusing to overwrite"; exit 1; }
done
log "queue start; data $D; total budget ${TOTAL_MIN} min"
run_stage() {  # name nominal_min eval_reserve_min cmd...
  local name=$1 nominal=$2 reserve=$3; shift 3
  local b=$(budget $nominal)
  if [ $b -le 1 ]; then log "SKIP $name: no time left"; return; fi
  mkdir -p $R/$name
  log "start $name: budget ${b} min (eval reserve ${reserve} min)"
  timeout --signal=TERM --kill-after=3m $(( b + 2 ))m "$@" --deadline-min $b --eval-reserve-min $reserve 2>&1 | tee -a $R/$name/train.log
  log "end $name rc=${PIPESTATUS[0]} (remaining $(remaining_min) min)"
}
run_stage encod 5 1 python train/train_unified_small.py --arch encod --data $D --run $R/encod --seed 42
run_stage bytecnn 10 1.5 python train/train_unified_small.py --arch bytecnn --data $D --run $R/bytecnn --seed 42
run_stage bilstm_attn 20 3 python train/train_unified_small.py --arch bilstm_attn --data $D --run $R/bilstm_attn --seed 42
run_stage byt5 60 12 python train/train_byt5_full.py --data $D --run $R/byt5 --epochs 1 --max-steps 1250 \
  --micro-batch 8 --accum 4 --lr-encoder 1e-5 --lr-head 1e-4 --weight-decay 0.01 --warmup 0.05 --clip 1.0 \
  --eval-every-steps 250 --select-metric auroc --ckpt-every 0 --eval-batch 64 --seed 42
log "consolidated evaluation"
python eval/unified_eval.py --task $D --runs $R/encod $R/bytecnn $R/bilstm_attn $R/byt5 --out $O 2>&1 | tail -40 | tee -a $Q
python eval/compare_baselines.py --eval $O --task $D --runs $R/encod $R/bytecnn $R/bilstm_attn $R/byt5 --out $O 2>&1 | tee -a $Q
log "QUEUE COMPLETE after $(( ( $(date +%s) - T0 ) / 60 )) min - GPU idle, pod can be stopped"
touch $O/QUEUE_COMPLETE
