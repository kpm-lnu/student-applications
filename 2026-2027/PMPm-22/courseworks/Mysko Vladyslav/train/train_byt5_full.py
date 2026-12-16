import argparse, csv, json, math, os, random, signal, time

T_START = time.time()
STOP = {"flag": False}
from pathlib import Path

import numpy as np
import torch
from torch import nn


def to_ids(x_uint8: np.ndarray) -> torch.Tensor:
    assert x_uint8.dtype == np.uint8
    ids = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(torch.long) + 3
    return ids


class ByT5Binary(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.d_model, 2)

    def forward(self, ids):
        h = self.encoder(input_ids=ids).last_hidden_state
        return self.head(self.drop(h.mean(dim=1)))


def load_encoder(name):
    from transformers import T5EncoderModel
    try:
        return T5EncoderModel.from_pretrained(name, local_files_only=True, use_kernels=False)
    except TypeError:
        return T5EncoderModel.from_pretrained(name, local_files_only=True)


def metrics_from(y, p, thr=0.5):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score, roc_auc_score, average_precision_score)
    pred = (p >= thr).astype(int)
    m = {"n": int(len(y)), "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0),
         "confusion_matrix[[tn,fp],[fn,tp]]": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    if len(set(y)) == 2:
        m["auroc"] = roc_auc_score(y, p)
        m["pr_auc"] = average_precision_score(y, p)
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in m.items()}


@torch.no_grad()
def predict(model, X, dev, bs, amp):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out.append(model(to_ids(np.asarray(X[i:i + bs])).to(dev, non_blocking=True)).float().cpu())
    lg = torch.cat(out)
    return lg, torch.softmax(lg, 1)[:, 1].numpy()


def save_atomic(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def plots(run, curve, hist, y, p, cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    pd_ = run / "plots"
    pd_.mkdir(exist_ok=True)
    if curve:
        s = np.array([c["step"] for c in curve]); l = np.array([c["loss"] for c in curve])
        plt.figure(figsize=(7, 4)); plt.plot(s, l, alpha=.35, label="train loss (per log)")
        k = max(1, len(l) // 30); plt.plot(s, np.convolve(l, np.ones(k) / k, "same"), label=f"moving avg ({k})")
        if hist:
            plt.scatter([h["global_step"] for h in hist], [h["val"]["loss"] for h in hist], c="r", zorder=3, label="val loss (epoch end)")
        plt.xlabel("optimizer step"); plt.ylabel("cross-entropy"); plt.legend(); plt.tight_layout(); plt.savefig(pd_ / "loss_curve.png", dpi=120); plt.close()
    if hist:
        e = [h["epoch"] for h in hist]
        plt.figure(figsize=(7, 4))
        for k in ("accuracy", "auroc", "f1"):
            plt.plot(e, [h["val"][k] for h in hist], marker="o", label=f"val {k}")
        plt.xlabel("epoch"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(pd_ / "val_metrics.png", dpi=120); plt.close()
    if y is not None:
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(xlabel="FPR", ylabel="TPR", title="Test ROC")
        ax[1].plot(rc, pr); ax[1].set(xlabel="recall", ylabel="precision", title="Test PR")
        plt.tight_layout(); plt.savefig(pd_ / "test_roc_pr.png", dpi=120); plt.close()
        plt.figure(figsize=(4.5, 4)); plt.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i][j], ha="center", va="center")
        plt.xticks([0, 1], ["legit", "ENC"]); plt.yticks([0, 1], ["legit", "ENC"]); plt.xlabel("predicted"); plt.ylabel("true")
        plt.title("Test confusion matrix"); plt.tight_layout(); plt.savefig(pd_ / "test_confusion.png", dpi=120); plt.close()
        plt.figure(figsize=(7, 4)); plt.hist(p[y == 0], 50, alpha=.6, label="legit (class 0)"); plt.hist(p[y == 1], 50, alpha=.6, label="ENC")
        plt.xlabel("P(encrypted)"); plt.legend(); plt.tight_layout(); plt.savefig(pd_ / "test_score_hist.png", dpi=120); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--model", default="google/byt5-small")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr-encoder", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=400)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (0 = no limit)")
    ap.add_argument("--eval-every-steps", type=int, default=0, help="validate every N optimizer steps (0 = epoch end only)")
    ap.add_argument("--select-metric", choices=["accuracy", "auroc"], default="accuracy")
    ap.add_argument("--deadline-min", type=float, default=0, help="wall-clock budget for the whole run incl. evaluation")
    ap.add_argument("--eval-reserve-min", type=float, default=10, help="reserved at the end for test evaluation")
    ap.add_argument("--smoke", type=int, default=0, help="run N optimizer steps on real data, check grads/memory, exit")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    amp = not a.no_bf16 and torch.cuda.is_bf16_supported()
    a.run.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, bf16=amp)
    import transformers
    cfg["transformers"] = transformers.__version__
    (a.run / "config.json").write_text(json.dumps(cfg, indent=1))

    Xtr = np.load(a.data / "train.npy", mmap_mode="r"); Xva = np.load(a.data / "val.npy")
    ytr = np.loadtxt(a.data / "train_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    yva = np.loadtxt(a.data / "val_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    print(f"data: train {Xtr.shape} classes {np.bincount(ytr).tolist()} | val {Xva.shape} classes {np.bincount(yva).tolist()}", flush=True)
    ids0 = to_ids(np.asarray(Xtr[:4]))
    assert ids0.dtype == torch.long and int(ids0.min()) >= 3 and int(ids0.max()) <= 258
    assert torch.equal(ids0 - 3, torch.from_numpy(np.asarray(Xtr[:4])).long()), "byte->id mapping broken"

    model = ByT5Binary(load_encoder(a.model), a.dropout).to(dev)
    n_all = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.parameters()), "some parameters are frozen"
    print(f"params: total {n_all/1e6:.2f}M, encoder {n_enc/1e6:.2f}M, all trainable", flush=True)
    no_decay = lambda n: "layer_norm" in n or n.endswith(".bias")
    groups = [
        {"params": [p for n, p in model.encoder.named_parameters() if not no_decay(n)], "lr": a.lr_encoder, "weight_decay": a.weight_decay},
        {"params": [p for n, p in model.encoder.named_parameters() if no_decay(n)], "lr": a.lr_encoder, "weight_decay": 0.0},
        {"params": list(model.head.parameters()), "lr": a.lr_head, "weight_decay": a.weight_decay},
    ]
    opt = torch.optim.AdamW(groups, fused=True)
    steps_per_epoch = math.ceil(len(Xtr) / (a.micro_batch * a.accum))
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    crit = nn.CrossEntropyLoss()

    if a.smoke:
        model.train()
        torch.cuda.reset_peak_memory_stats()
        perm = np.random.default_rng(a.seed).permutation(len(Xtr))[: a.smoke * a.micro_batch * a.accum]
        t0 = time.time()
        for s in range(a.smoke):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for j in range(a.accum):
                b = np.sort(perm[(s * a.accum + j) * a.micro_batch:(s * a.accum + j + 1) * a.micro_batch])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    loss = crit(model(to_ids(np.asarray(Xtr[b])).to(dev)).float(), torch.from_numpy(ytr[b]).to(dev)) / a.accum
                loss.backward(); tot += loss.item()
            gn = {k: float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for n, p in model.named_parameters() if k in n and p.grad is not None])))
                  for k in ("encoder.shared", "block.0.", "block.11.", "final_layer_norm", "head.")}
            missing = [n for n, p in model.named_parameters() if p.grad is None]
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step(); sched.step()
            print(f"smoke step {s+1}: loss {tot:.4f} finite={math.isfinite(tot)} grad_norms {json.dumps({k: round(v, 5) for k, v in gn.items()})} "
                  f"params_without_grad={len(missing)}", flush=True)
            assert math.isfinite(tot) and not missing and all(v > 0 for v in gn.values())
        torch.cuda.synchronize()
        n = a.smoke * a.accum * a.micro_batch
        print(f"smoke OK: {n} real samples in {time.time()-t0:.1f}s ({n/(time.time()-t0):.1f} samples/s incl. warm-up), "
              f"peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
        return

    deadline = T_START + a.deadline_min * 60 if a.deadline_min else float("inf")
    train_end = deadline - a.eval_reserve_min * 60
    st = {"epoch": 0, "micro": 0, "global_step": 0, "history": [], "best": None, "train_seconds": 0.0, "stop_reason": None}
    curve = []
    if (a.run / "last.pt").exists():
        c = torch.load(a.run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"])
        st = c["state"]; curve = c.get("curve", [])
        print(f"RESUMED at epoch {st['epoch']} micro-batch {st['micro']} global step {st['global_step']}", flush=True)

    def ckpt():
        if a.ckpt_every:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "state": st, "curve": curve}, a.run / "last.pt")

    def key(vm):
        return (vm["auroc"], -vm["loss"]) if a.select_metric == "auroc" else (vm["accuracy"], -vm["loss"])

    def validate():
        lg, pv = predict(model, Xva, dev, a.eval_batch, amp)
        vm = metrics_from(yva, pv); vm["loss"] = float(nn.functional.cross_entropy(lg, torch.from_numpy(yva)))
        st["history"].append({"epoch": round(st["global_step"] / steps_per_epoch, 3), "global_step": st["global_step"],
                              "train_seconds_cum": st["train_seconds"], "val": vm})
        better = st["best"] is None or key(vm) > key(st["best"])
        if better:
            st["best"] = dict(vm, epoch=st["epoch"] + 1, global_step=st["global_step"])
            save_atomic(model.state_dict(), a.run / "best.pt")
        print(f"VAL step {st['global_step']}: acc {vm['accuracy']:.4f} bal_acc {vm['balanced_accuracy']:.4f} auroc {vm['auroc']:.4f} "
              f"f1 {vm['f1']:.4f} loss {vm['loss']:.4f} {'(best, saved)' if better else ''} "
              f"remaining_train_budget {max(0, train_end - time.time()):.0f}s", flush=True)
        (a.run / "history.json").write_text(json.dumps(st["history"], indent=1))
        model.train()

    n_micro = math.ceil(len(Xtr) / a.micro_batch)
    last_val_step = -1
    while st["epoch"] < a.epochs and st["stop_reason"] is None:
        perm = np.random.default_rng(a.seed + st["epoch"]).permutation(len(Xtr))
        model.train()
        t_ep, t_log, seen_log, run_loss = time.time(), time.time(), 0, 0.0
        opt.zero_grad(set_to_none=True)
        while st["micro"] < n_micro:
            b = np.sort(perm[st["micro"] * a.micro_batch:(st["micro"] + 1) * a.micro_batch])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(to_ids(np.asarray(Xtr[b])).to(dev, non_blocking=True))
            loss = crit(logits.float(), torch.from_numpy(ytr[b]).to(dev)) / a.accum
            loss.backward()
            run_loss += loss.item(); seen_log += len(b); st["micro"] += 1
            if st["micro"] % a.accum == 0 or st["micro"] == n_micro:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                st["global_step"] += 1
                if st["global_step"] % a.log_every == 0:
                    dt = time.time() - t_log
                    l = run_loss / a.log_every
                    curve.append({"step": st["global_step"], "epoch": st["epoch"], "loss": l, "lr_encoder": sched.get_last_lr()[0],
                                  "samples_per_s": seen_log / dt})
                    print(f"epoch {st['epoch']+1}/{a.epochs} step {st['global_step']}/{total} loss {l:.4f} "
                          f"lr_enc {sched.get_last_lr()[0]:.2e} {seen_log/dt:.1f} samples/s "
                          f"mem {torch.cuda.max_memory_reserved()/2**30:.1f} GiB", flush=True)
                    t_log, seen_log, run_loss = time.time(), 0, 0.0
                if a.eval_every_steps and st["global_step"] % a.eval_every_steps == 0:
                    st["train_seconds"] += time.time() - t_ep
                    validate(); last_val_step = st["global_step"]
                    t_ep = time.time()
                if a.ckpt_every and st["global_step"] % a.ckpt_every == 0:
                    st["train_seconds"] += time.time() - t_ep; t_ep = time.time()
                    ckpt()

                if a.max_steps and st["global_step"] >= a.max_steps:
                    st["stop_reason"] = f"max_steps {a.max_steps}"
                elif STOP["flag"]:
                    st["stop_reason"] = "sigterm"
                elif time.time() > train_end:
                    st["stop_reason"] = "deadline"
                if st["stop_reason"]:
                    break
        st["train_seconds"] += time.time() - t_ep
        if st["stop_reason"] is None:
            st["epoch"] += 1; st["micro"] = 0
        if last_val_step != st["global_step"]:
            validate(); last_val_step = st["global_step"]
        ckpt()
        with open(a.run / "train_curve.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(curve[0])) if curve else None
            if w:
                w.writeheader(); w.writerows(curve)
    st["stop_reason"] = st["stop_reason"] or "epochs completed"
    print(f"training stopped: {st['stop_reason']}; best val {a.select_metric} at step {st['best']['global_step']}: "
          f"auroc {st['best']['auroc']:.4f} acc {st['best']['accuracy']:.4f}", flush=True)


    model.load_state_dict(torch.load(a.run / "best.pt", map_location="cpu"))
    model.eval()
    Xte = np.load(a.data / "test.npy")
    tid = np.loadtxt(a.data / "test_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
    yte = np.loadtxt(a.data / "test_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    torch.cuda.synchronize(); t = time.time()
    _, pte = predict(model, Xte, dev, a.eval_batch, amp)
    torch.cuda.synchronize(); thr_s = time.time() - t
    thr = len(Xte) / thr_s
    with open(a.run / "predictions_test.csv", "w", newline="") as g:
        gw = csv.writer(g); gw.writerow(["fragment_id", "p_encrypted"]); gw.writerows((i, f"{p:.6f}") for i, p in zip(tid, pte))
    tm = metrics_from(yte, pte)
    lat = []
    with torch.no_grad():
        for i in range(220):
            x = to_ids(Xte[i:i + 1]).to(dev)
            torch.cuda.synchronize(); t = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                model(x)
            torch.cuda.synchronize(); lat.append(time.perf_counter() - t)
    lat = np.array(lat[20:]) * 1000
    timing = {"training_seconds": round(st["train_seconds"], 1), "epochs": st["epoch"], "optimizer_steps": st["global_step"],
              "params": int(n_all), "device": "cuda", "gpu": cfg["gpu"], "stop_reason": st["stop_reason"],
              "selection": f"val {a.select_metric}", "best_val_auroc": st["best"]["auroc"], "best_step": st["best"]["global_step"],
              "throughput_samples_per_s_batch64": round(thr, 1), "eval_batch": a.eval_batch,
              "latency_batch1_ms_mean": round(float(lat.mean()), 3), "latency_batch1_ms_std": round(float(lat.std()), 3),
              "skipped_eval_sets": []}
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    held = {}
    for name in ("test_aes256ctr", "test_chacha20", "test_interior"):
        hp = a.data / f"{name}.npy"
        if not hp.exists():
            continue
        Xh = np.load(hp)
        if time.time() + 1.3 * len(Xh) / thr + 10 > deadline:
            timing["skipped_eval_sets"].append(name); print(f"skip {name}: deadline", flush=True); continue
        hid = np.loadtxt(a.data / f"{name}_index.csv", delimiter=",", skiprows=1, usecols=0, dtype=np.int64)
        hy = np.loadtxt(a.data / f"{name}_index.csv", delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
        _, ph = predict(model, Xh, dev, a.eval_batch, amp)
        with open(a.run / f"predictions_{name}.csv", "w", newline="") as g:
            gw = csv.writer(g); gw.writerow(["fragment_id", "p_encrypted"]); gw.writerows((i, f"{p:.6f}") for i, p in zip(hid, ph))
        held[name] = {"n": int(len(ph)), "label": int(hy[0]), "rate_predicted_encrypted_at_0.5": float((ph >= 0.5).mean())}
    timing["wall_seconds_total"] = round(time.time() - T_START, 1)
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    out = {"task": a.data.name, "best_step": st["best"]["global_step"], "selection_rule": f"max val {a.select_metric}, tie -> min val loss",
           "val_best": st["best"], "test": tm, "heldout_sets": held, "timing": timing, "history": st["history"], "config": cfg}
    (a.run / "metrics.json").write_text(json.dumps(out, indent=1))
    try:
        plots(a.run, curve, st["history"], yte, pte, tm["confusion_matrix[[tn,fp],[fn,tp]]"])
    except Exception as ex:
        print(f"plotting failed: {ex}", flush=True)
    print("TEST:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in tm.items()}), flush=True)
    print("TIMING:", json.dumps(timing), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
