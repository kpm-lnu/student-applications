import argparse, csv, json, math, os, random, signal, sys, time
from pathlib import Path

import numpy as np
import torch
from torch import nn

T_START = time.time()
STOP = {"flag": False}
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_byt5_full as F


def trainable_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def build(seed, a):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    enc = F.load_encoder("google/byt5-small")
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.lora_dropout, target_modules=["q", "k", "v", "o"], bias="none")
    enc = get_peft_model(enc, cfg)
    torch.manual_seed(seed)
    model = F.ByT5Binary(enc, a.dropout)
    return model


def verify(model):
    names = [n for n, _ in model.named_parameters()]
    lora = [n for n, p in model.named_parameters() if "lora_" in n]
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(("lora_" in n) or n.startswith("head.") for n in trainable), "non-LoRA encoder parameter is trainable"
    assert not any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n and not n.startswith("head."))
    wrapped = sorted({n.split(".lora_")[0].rsplit(".", 1)[-1] for n in lora})
    blocks = sorted({int(n.split("block.")[1].split(".")[0]) for n in lora})
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_lora = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    n_head = sum(p.numel() for p in model.head.parameters())
    info = {"lora_tensors": len(lora), "lora_target_module_names": wrapped, "blocks_with_lora": blocks,
            "n_lora_modules": len(lora) // 2, "params_total": n_total, "params_trainable": n_train,
            "params_lora": n_lora, "params_head": n_head, "trainable_percent": 100 * n_train / n_total,
            "params_frozen_base": n_total - n_train}
    assert wrapped == ["k", "o", "q", "v"] and len(blocks) == 12 and info["n_lora_modules"] == 48, info
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--ablation", type=Path, default=None, help="byte_order_ablation dir (orig/shuffled/block8.npy)")
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05); ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr-adapter", type=float, default=2e-4); ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01); ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=8); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=1250); ap.add_argument("--eval-every-steps", type=int, default=250)
    ap.add_argument("--eval-batch", type=int, default=64); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-min", type=float, default=0); ap.add_argument("--eval-reserve-min", type=float, default=14)
    ap.add_argument("--smoke", type=int, default=0, help="N optimizer steps: check grads, save/restore, exit")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    random.seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda"); amp = torch.cuda.is_bf16_supported()
    deadline = T_START + a.deadline_min * 60 if a.deadline_min else float("inf")
    train_end = deadline - a.eval_reserve_min * 60
    a.run.mkdir(parents=True, exist_ok=True)
    Xtr = np.load(a.data / "train.npy"); Xva = np.load(a.data / "val.npy")
    ytr = np.loadtxt(a.data / "train_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    yva = np.loadtxt(a.data / "val_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    vid = np.loadtxt(a.data / "val_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    model = build(a.seed, a).to(dev)
    info = verify(model)
    print("LoRA verification:", json.dumps(info), flush=True)
    base_ref = model.encoder.base_model.model.encoder.block[5].layer[0].SelfAttention.q.base_layer.weight.detach().clone()
    lora_params = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr_adapter, "weight_decay": a.weight_decay},
                             {"params": list(model.head.parameters()), "lr": a.lr_head, "weight_decay": a.weight_decay}], fused=True)
    total = min(math.ceil(len(Xtr) / (a.micro_batch * a.accum)), a.max_steps if not a.smoke else a.smoke)
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    crit = nn.CrossEntropyLoss()
    perm = np.random.default_rng(a.seed).permutation(len(Xtr))
    st = {"global_step": 0, "micro": 0, "history": [], "best": None, "train_seconds": 0.0, "stop_reason": None, "samples": 0}
    curve = []
    torch.cuda.reset_peak_memory_stats()

    def validate():
        lg, pv = F.predict(model, Xva, dev, a.eval_batch, amp)
        vm = F.metrics_from(yva, pv); vm["loss"] = float(nn.functional.cross_entropy(lg, torch.from_numpy(yva)))
        st["history"].append({"global_step": st["global_step"], "epoch": round(st["global_step"] / total, 3),
                              "train_seconds_cum": st["train_seconds"], "val": vm})
        better = st["best"] is None or (vm["auroc"], -vm["loss"]) > (st["best"]["auroc"], -st["best"]["loss"])
        if better:
            st["best"] = dict(vm, global_step=st["global_step"])
            F.save_atomic(trainable_state(model), a.run / "best_lora_head.pt")
        print(f"VAL step {st['global_step']}: acc {vm['accuracy']:.4f} auroc {vm['auroc']:.4f} f1 {vm['f1']:.4f} loss {vm['loss']:.4f} "
              f"{'(best, saved)' if better else ''} remaining_train_budget {max(0, train_end - time.time()):.0f}s", flush=True)
        (a.run / "history.json").write_text(json.dumps(st["history"], indent=1))
        model.train()

    model.train(); opt.zero_grad(set_to_none=True)
    t0 = t_log = time.time(); seen_log = 0; run_loss = 0.0
    n_micro = math.ceil(len(Xtr) / a.micro_batch)
    while st["micro"] < n_micro and st["stop_reason"] is None:
        b = np.sort(perm[st["micro"] * a.micro_batch:(st["micro"] + 1) * a.micro_batch])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(F.to_ids(Xtr[b]).to(dev, non_blocking=True))
        loss = crit(logits.float(), torch.from_numpy(ytr[b]).to(dev)) / a.accum
        loss.backward(); run_loss += loss.item(); seen_log += len(b); st["micro"] += 1; st["samples"] += len(b)
        if st["micro"] % a.accum and st["micro"] != n_micro:
            continue
        if a.smoke:
            g_lora = [p.grad.norm().item() for p in lora_params if p.grad is not None]
            g_head = [p.grad.norm().item() for p in model.head.parameters()]
            frozen_with_grad = sum(1 for n, p in model.named_parameters() if not p.requires_grad and p.grad is not None)
            print(f"smoke step {st['global_step']+1}: loss {run_loss:.4f} lora grads {len(g_lora)}/{len(lora_params)} nonzero "
                  f"{sum(g > 0 for g in g_lora)} (B starts at 0 -> A grads 0 at step 1 is expected) head grad {sum(g_head):.4f} "
                  f"frozen params with grad {frozen_with_grad}", flush=True)
            assert frozen_with_grad == 0 and all(g > 0 for g in g_head) and math.isfinite(run_loss)
            run_loss = 0.0
        torch.nn.utils.clip_grad_norm_(lora_params + list(model.head.parameters()), a.clip)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); st["global_step"] += 1
        if not a.smoke and st["global_step"] % 25 == 0:
            dt = time.time() - t_log
            curve.append({"step": st["global_step"], "loss": run_loss / 25, "samples_per_s": seen_log / dt})
            print(f"step {st['global_step']}/{total} loss {run_loss/25:.4f} {seen_log/dt:.1f} samples/s "
                  f"mem alloc {torch.cuda.max_memory_allocated()/2**30:.1f} GiB reserved {torch.cuda.max_memory_reserved()/2**30:.1f} GiB", flush=True)
            t_log = time.time(); seen_log = 0; run_loss = 0.0
        if a.smoke and st["global_step"] >= a.smoke:
            break
        if st["global_step"] % a.eval_every_steps == 0:
            st["train_seconds"] += time.time() - t0; validate(); t0 = time.time()
        if st["global_step"] >= total:
            st["stop_reason"] = f"max_steps {total}"
        elif STOP["flag"]:
            st["stop_reason"] = "sigterm"
        elif time.time() > train_end:
            st["stop_reason"] = "deadline"
    st["train_seconds"] += time.time() - t0
    peak = {"peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    base_now = model.encoder.base_model.model.encoder.block[5].layer[0].SelfAttention.q.base_layer.weight
    assert torch.equal(base_ref, base_now.detach()), "frozen base weight changed"
    if a.smoke:
        sd = trainable_state(model); F.save_atomic(sd, a.run / "smoke_lora_head.pt")
        m2 = build(a.seed, a).to(dev); m2.load_state_dict(torch.load(a.run / "smoke_lora_head.pt"), strict=False)
        ok = all(torch.equal(v.to(dev), dict(m2.named_parameters())[k].detach()) for k, v in sd.items())
        os.remove(a.run / "smoke_lora_head.pt")
        print(f"smoke OK: base weights unchanged, restore exact={ok}, {st['samples']} samples in {st['train_seconds']:.1f}s, {peak}", flush=True)
        assert ok
        return
    if not st["history"] or st["history"][-1]["global_step"] != st["global_step"]:
        validate()
    print(f"training stopped: {st['stop_reason']}; best val AUROC {st['best']['auroc']:.4f} at step {st['best']['global_step']}", flush=True)

    best = torch.load(a.run / "best_lora_head.pt", map_location="cpu")
    missing = set(best) - {n for n, _ in model.named_parameters()}
    assert not missing
    model.load_state_dict(best, strict=False)
    assert all(torch.equal(v.to(dev), dict(model.named_parameters())[k].detach()) for k, v in best.items()), "restore mismatch"
    model.encoder.save_pretrained(a.run / "best_adapter")
    torch.save({k: v for k, v in best.items() if k.startswith("head.")}, a.run / "best_head.pt")
    ckpt_mb = (sum(f.stat().st_size for f in (a.run / "best_adapter").rglob("*") if f.is_file()) + (a.run / "best_head.pt").stat().st_size) / 2**20
    model.encoder = model.encoder.merge_and_unload()
    model.eval()
    timing = {"method": "LoRA r=16 alpha=32 (q,k,v,o), merged for inference", **{k: info[k] for k in ("params_total", "params_trainable", "params_lora", "params_head", "trainable_percent")},
              "params": int(sum(p.numel() for p in model.parameters())), "training_seconds": round(st["train_seconds"], 1),
              "optimizer_steps": st["global_step"], "train_samples": st["samples"],
              "train_samples_per_s": round(st["samples"] / max(st["train_seconds"], 1e-9), 1), **peak,
              "checkpoint_mb_adapter_plus_head": round(ckpt_mb, 2), "stop_reason": st["stop_reason"], "selection": "val AUROC",
              "best_val_auroc": st["best"]["auroc"], "best_step": st["best"]["global_step"], "skipped_eval_sets": [], "device": "cuda",
              "gpu": torch.cuda.get_device_name(0)}

    def save_preds(stem, ids, p):
        with open(a.run / f"predictions_{stem}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["fragment_id", "p_encrypted"]); w.writerows((int(i), f"{v:.6f}") for i, v in zip(ids, p))

    Xte = np.load(a.data / "test.npy"); tid = np.loadtxt(a.data / "test_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    torch.cuda.synchronize(); t = time.time(); _, pte = F.predict(model, Xte, dev, a.eval_batch, amp); torch.cuda.synchronize()
    thr = len(Xte) / (time.time() - t)
    save_preds("test", tid, pte)
    timing["throughput_samples_per_s_batch64"] = round(thr, 1)
    lat = []
    with torch.no_grad():
        for i in range(220):
            x = F.to_ids(Xte[i:i + 1]).to(dev); torch.cuda.synchronize(); t = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                model(x)
            torch.cuda.synchronize(); lat.append(time.perf_counter() - t)
    lat = np.array(lat[20:]) * 1000
    timing.update(latency_batch1_ms_mean=round(float(lat.mean()), 3), latency_batch1_ms_std=round(float(lat.std()), 3))
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    optional = [("val", Xva, vid)]
    if a.ablation:
        aid = np.loadtxt(a.ablation / "subset_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
        optional += [(f"abl_{n}", np.load(a.ablation / f"{n}.npy"), aid) for n in ("orig", "shuffled", "block8")]
    for stem in ("test_aes256ctr", "test_chacha20", "test_interior"):
        optional.append((stem, None, None))
    for stem, X, ids in optional:
        if X is None:
            X = np.load(a.data / f"{stem}.npy"); ids = np.loadtxt(a.data / f"{stem}_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
        if time.time() + 1.3 * len(X) / thr + 10 > deadline:
            timing["skipped_eval_sets"].append(stem); print(f"skip {stem}: deadline", flush=True); continue
        _, p = F.predict(model, X, dev, a.eval_batch, amp)
        save_preds(stem, ids, p); print(f"saved predictions_{stem}", flush=True)
        (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    timing["wall_seconds_total"] = round(time.time() - T_START, 1)
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    (a.run / "metrics.json").write_text(json.dumps({"test": F.metrics_from(np.loadtxt(a.data / "test_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64), pte),
                                                    "val_best": st["best"], "timing": timing, "lora": info, "history": st["history"], "curve": curve}, indent=1))
    print("TIMING:", json.dumps(timing), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
