#!/usr/bin/env bash
set -u
cd /workspace/coursework
export HF_HOME=/workspace/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
DEADLINE=$(date -u -d "2026-12-10 22:10:00" +%s); REPORT_RESERVE=300
O=results/final_extensions; L=$O/logs/orchestrator.log
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $L; }
mins_left() { echo $(( (DEADLINE - REPORT_RESERVE - $(date +%s)) / 60 )); }
log "orchestrator start; minutes until report reserve: $(mins_left)"
while ! grep -q "^byt5: done" $O/logs/final_infer.log 2>/dev/null; do
  grep -q Traceback $O/logs/final_infer.log 2>/dev/null && { log "final_infer FAILED (no retry)"; break; }; sleep 10; done
log "inference job finished"
mkdir -p runs/baselines40k/byt5_lora_smoke
python train/train_byt5_lora.py --data data/unified_1024_b40k --run runs/baselines40k/byt5_lora_smoke --smoke 10 2>&1 | tee $O/logs/lora_smoke.log
if grep -q "^smoke OK" $O/logs/lora_smoke.log; then
  B=$(mins_left)
  log "smoke OK; starting LoRA with deadline ${B} min"
  if [ $B -gt 15 ]; then
    mkdir -p runs/baselines40k/byt5_lora
    timeout --signal=TERM --kill-after=2m $(( B + 1 ))m python train/train_byt5_lora.py --data data/unified_1024_b40k \
      --run runs/baselines40k/byt5_lora --ablation $O/byte_order_ablation --max-steps 1250 --eval-every-steps 250 \
      --micro-batch 8 --accum 4 --lr-adapter 2e-4 --lr-head 1e-4 --weight-decay 0.01 --warmup 0.05 --clip 1.0 \
      --seed 42 --deadline-min $B --eval-reserve-min 13 2>&1 | tee runs/baselines40k/byt5_lora/train.log
    log "LoRA finished rc=${PIPESTATUS[0]}"
  else log "SKIP LoRA: only ${B} min left"; fi
else log "LoRA smoke test FAILED -> LoRA skipped (no retry)"; fi
python eval/final_report.py 2>&1 | tee $O/logs/final_report.log
log "orchestrator done"
touch $O/QUEUE_COMPLETE
