import argparse, csv, json, math, os, signal, sys, time

T_START = time.time()
STOP = {"flag": False}
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))


class EnCoDMLP(nn.Module):
    def __init__(self, widths=(256, 512, 256, 64, 2)):
        super().__init__()
        L = []
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            L.append(nn.Linear(a, b))
            if i < len(widths) - 2:
                L.append(nn.ReLU())
        self.net = nn.Sequential(*L)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer("lo", torch.zeros(256)); self.register_buffer("hi", torch.ones(256))

    @staticmethod
    def hist(x):
        h = torch.zeros(x.shape[0], 256, device=x.device).scatter_add_(1, x, torch.ones_like(x, dtype=torch.float32))
        return h / x.shape[1]

    def forward(self, x):
        h = (2 * (self.hist(x) - self.lo) / (self.hi - self.lo).clamp_min(1e-12))
        return self.net(h)


class BiLSTMAttn(nn.Module):
    def __init__(self, emb=64, hidden=128, layers=1, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(256, emb)
        self.lstm = nn.LSTM(emb, hidden, num_layers=layers, batch_first=True, bidirectional=True)
        self.att = nn.Sequential(nn.Linear(2 * hidden, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 2))

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        a = torch.softmax(self.att(h).squeeze(-1), dim=1)
        return self.head((a.unsqueeze(-1) * h).sum(1))


def build(arch):
    if arch == "encod":
        return EnCoDMLP()
    if arch == "bytecnn":
        from cnn import EmbByteCNN
        return EmbByteCNN()
    if arch == "bilstm_attn":
        return BiLSTMAttn()
    raise ValueError(arch)


DEFAULTS = {
    "encod": dict(opt="adam", lr=1e-3, weight_decay=0.0, batch=64, max_epochs=100, patience=5),
    "bytecnn": dict(opt="adamw", lr=1e-3, weight_decay=1e-2, batch=256, max_epochs=30, patience=4),
    "bilstm_attn": dict(opt="adamw", lr=1e-3, weight_decay=1e-2, batch=256, max_epochs=30, patience=4),
}


def labels(p):
    return np.loadtxt(p, delimiter=",", skiprows=1, usecols=1, dtype=np.int64)


def ids_of(p):
    return np.loadtxt(p, delimiter=",", skiprows=1, usecols=0, dtype=np.int64)


@torch.no_grad()
def predict(model, X, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev).long()).float().cpu())
    lg = torch.cat(out)
    return lg, torch.softmax(lg, 1)[:, 1].numpy()


def save_atomic(obj, path):
    torch.save(obj, str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(DEFAULTS), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    for k in ("lr", "weight_decay"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float)
    for k in ("batch", "max_epochs", "patience"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, default=0, help="smoke tests only: random train subset")
    ap.add_argument("--device")
    ap.add_argument("--deadline-min", type=float, default=0, help="wall-clock budget for this whole run incl. evaluation")
    ap.add_argument("--eval-reserve-min", type=float, default=1.5, help="reserved at the end for test evaluation")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    hp = dict(DEFAULTS[a.arch])
    for k in hp:
        if getattr(a, k, None) is not None:
            hp[k] = getattr(a, k)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a.run.mkdir(parents=True, exist_ok=True)
    cfg = dict(arch=a.arch, data=str(a.data), seed=a.seed, hp=hp, device=str(dev), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
    (a.run / "config.json").write_text(json.dumps(cfg, indent=1))
    Xtr, Xva = np.load(a.data / "train.npy"), np.load(a.data / "val.npy")
    ytr, yva = labels(a.data / "train_index.csv"), labels(a.data / "val_index.csv")
    if a.limit_train:
        keep = np.sort(np.random.default_rng(a.seed).choice(len(Xtr), a.limit_train, replace=False))
        Xtr, ytr = Xtr[keep], ytr[keep]
    print(f"[{a.arch}] train {Xtr.shape} {np.bincount(ytr).tolist()} val {Xva.shape} {np.bincount(yva).tolist()} device {dev}", flush=True)
    model = build(a.arch).to(dev)
    if a.arch == "encod":
        lo, hi = torch.full((256,), float("inf")), torch.full((256,), -float("inf"))
        for i in range(0, len(Xtr), 8192):
            h = EnCoDMLP.hist(torch.from_numpy(Xtr[i:i + 8192]).long()).float()
            lo, hi = torch.minimum(lo, h.min(0).values), torch.maximum(hi, h.max(0).values)
        model.lo.copy_(lo.to(dev)); model.hi.copy_(hi.to(dev))
    nparams = sum(p.numel() for p in model.parameters())
    opt = (torch.optim.Adam(model.parameters(), lr=hp["lr"]) if hp["opt"] == "adam"
           else torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    crit = nn.CrossEntropyLoss()
    from sklearn.metrics import roc_auc_score
    deadline = T_START + a.deadline_min * 60 if a.deadline_min else float("inf")
    train_end = deadline - a.eval_reserve_min * 60
    st = {"epoch": 0, "best": -float("inf"), "bad": 0, "history": [], "train_seconds": 0.0, "done": False, "stop_reason": None}
    if (a.run / "last.pt").exists():
        c = torch.load(a.run / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); st = c["state"]
        print(f"RESUMED after epoch {st['epoch']}", flush=True)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    last_epoch_cost = None
    while not st["done"]:
        if st["epoch"] >= hp["max_epochs"]:
            st["stop_reason"] = "max_epochs"; break
        if STOP["flag"]:
            st["stop_reason"] = "sigterm"; break
        if last_epoch_cost and time.time() + last_epoch_cost > train_end:
            st["stop_reason"] = f"deadline: next epoch (~{last_epoch_cost:.0f}s) does not fit"; break
        model.train()
        g = torch.Generator().manual_seed(a.seed + st["epoch"])
        perm = torch.randperm(len(Xtr), generator=g)
        t0, tot, seen, partial = time.time(), 0.0, 0, False
        for i in range(0, len(perm), hp["batch"]):
            if STOP["flag"] or time.time() > train_end:
                partial = True; break
            b = perm[i:i + hp["batch"]]
            x, y = Xtr_t[b].to(dev, non_blocking=True).long(), ytr_t[b].to(dev, non_blocking=True)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            if a.arch != "encod":
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item() * len(b); seen += len(b)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ep_s = time.time() - t0
        tv = time.time()
        lg, pv = predict(model, Xva, dev)
        vloss = float(nn.functional.cross_entropy(lg, torch.from_numpy(yva)))
        vacc = float(((pv >= 0.5) == yva).mean()); vauc = float(roc_auc_score(yva, pv))
        val_s = time.time() - tv
        sched.step(vloss)
        st["train_seconds"] += ep_s
        st["history"].append({"epoch": st["epoch"] + 1, "partial_epoch": partial, "samples_seen": seen,
                              "train_loss": tot / max(seen, 1), "val_loss": vloss, "val_acc": vacc, "val_auroc": vauc,
                              "lr": opt.param_groups[0]["lr"], "epoch_seconds": round(ep_s, 1), "val_seconds": round(val_s, 1),
                              "train_samples_per_s": round(seen / max(ep_s, 1e-9), 1)})
        if vauc > st["best"] + 1e-5:
            st["best"], st["bad"] = vauc, 0
            save_atomic(model.state_dict(), a.run / "best.pt")
        else:
            st["bad"] += 1
            if st["bad"] >= hp["patience"]:
                st["done"], st["stop_reason"] = True, "early_stopping"
        st["epoch"] += 1
        last_epoch_cost = (ep_s * len(Xtr) / max(seen, 1)) + val_s + 5
        print(f"[{a.arch}] epoch {st['epoch']}{' (partial)' if partial else ''} train_loss {tot/max(seen,1):.4f} val_loss {vloss:.4f} "
              f"val_acc {vacc:.4f} val_auroc {vauc:.4f} ({ep_s:.0f}s, {seen/max(ep_s,1e-9):.0f} samples/s) bad={st['bad']} "
              f"remaining_train_budget {max(0, train_end - time.time()):.0f}s", flush=True)
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": st}, a.run / "last.pt")
        (a.run / "history.json").write_text(json.dumps(st["history"], indent=1))
        if partial:
            st["stop_reason"] = "sigterm" if STOP["flag"] else "deadline (mid-epoch)"; break
    print(f"[{a.arch}] training stopped: {st['stop_reason']}; best val AUROC {st['best']:.4f}", flush=True)
    model.load_state_dict(torch.load(a.run / "best.pt", map_location="cpu"))
    model.eval()
    timing = {"training_seconds": round(st["train_seconds"], 1), "epochs": st["epoch"], "params": int(nparams), "device": str(dev),
              "gpu": cfg["gpu"], "stop_reason": st["stop_reason"], "best_val_auroc": st["best"], "selection": "val AUROC",
              "skipped_eval_sets": []}

    def write_preds(stem, p):
        with open(a.run / f"predictions_{stem}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["fragment_id", "p_encrypted"])
            w.writerows(zip(ids_of(a.data / f"{stem}_index.csv").tolist(), [f"{v:.6f}" for v in p]))


    Xte = np.load(a.data / "test.npy")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time(); _, p = predict(model, Xte, dev, 256)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    test_s = time.time() - t
    timing["throughput_samples_per_s_batch256"] = round(len(Xte) / test_s, 1)
    write_preds("test", p)
    lat = []
    with torch.no_grad():
        for i in range(220):
            x = torch.from_numpy(Xte[i:i + 1]).to(dev).long()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter(); model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat.append(time.perf_counter() - t)
    lat = np.array(lat[20:]) * 1000
    timing.update(latency_batch1_ms_mean=round(float(lat.mean()), 4), latency_batch1_ms_std=round(float(lat.std()), 4))
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))

    for stem in ("test_aes256ctr", "test_chacha20", "test_interior"):
        tp = a.data / f"{stem}.npy"
        if not tp.exists():
            continue
        X = np.load(tp)
        need = 1.5 * len(X) / timing["throughput_samples_per_s_batch256"] + 5
        if time.time() + need > deadline:
            timing["skipped_eval_sets"].append(stem); print(f"[{a.arch}] skip {stem}: deadline", flush=True); continue
        _, p = predict(model, X, dev, 256)
        write_preds(stem, p)
    timing["wall_seconds_total"] = round(time.time() - T_START, 1)
    (a.run / "timing.json").write_text(json.dumps(timing, indent=1))
    print(f"[{a.arch}] DONE {json.dumps(timing)}", flush=True)

if __name__ == "__main__":
    main()
