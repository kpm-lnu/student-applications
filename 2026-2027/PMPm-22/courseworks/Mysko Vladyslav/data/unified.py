import argparse, csv, hashlib, io, json, os, pickle, re, struct, subprocess, sys, tempfile, zipfile, zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from build_fragments import allocate
from common import seed_from

CFG = None
SIG_7Z = b"7z\xbc\xaf\x27\x1c"


def log(*a):
    print(*a, flush=True)


def zip_payload(data):
    iv, members = [], []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for i in z.infolist():
            if i.is_dir():
                continue
            o = i.header_offset
            if data[o:o + 4] != b"PK\x03\x04":
                continue
            n, e = struct.unpack("<HH", data[o + 26:o + 30])
            s = o + 30 + n + e
            ext = i.filename.rsplit(".", 1)[-1].lower() if "." in i.filename.rsplit("/", 1)[-1] else ""
            key = f"{i.file_size}:{i.CRC:08x}:{i.compress_size}:{i.compress_type}"
            members.append({"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}", "method": i.compress_type})
            if i.compress_type == 8 and i.compress_size >= CFG["frag"]:
                iv.append({"start": s, "end": s + i.compress_size, "algo": "deflate", "inner_ext": ext, "key": key})
    return iv, members


def sevenz_payload(data, path_hint):
    assert data[:6] == SIG_7Z
    nho = struct.unpack("<Q", data[12:20])[0]
    with tempfile.NamedTemporaryFile(suffix=".7z") as t:
        t.write(data); t.flush()
        out = subprocess.run(["7z", "l", "-slt", t.name], capture_output=True, text=True).stdout
    head, _, body = out.partition("----------")
    method = (re.search(r"^Method = (.*)$", body, re.M) or re.search(r"^Method = (.*)$", head, re.M))
    method = method.group(1) if method else "?"
    members = []
    for blk in body.strip().split("\n\n"):
        f = dict(re.findall(r"^(\w[\w ]*) = (.*)$", blk, re.M))
        if f.get("Path") and f.get("Size") and not f.get("Attributes", "").startswith("D") and f.get("CRC"):
            members.append({"name": f["Path"], "size": int(f["Size"]), "crc": f["CRC"].lower(), "method": f.get("Method")})
    algo = "lzma2" if method.upper().startswith("LZMA2") else "lzma" if method.upper().startswith("LZMA") else method
    return [{"start": 32, "end": 32 + nho, "algo": algo, "inner_ext": "", "key": None, "method": method}], members


def jpeg_payload(data):
    if data[:2] != b"\xff\xd8":
        return [], {"error": "no SOI"}
    i, sos, progressive = 2, None, False
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            break
        m = data[i + 1]
        if m in (0xC2, 0xC6, 0xCA, 0xCE):
            progressive = True
        if m == 0xDA:
            sos = i + 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
            break
        if m == 0xFF:
            i += 1; continue
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2; continue
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    eoi = data.rfind(b"\xff\xd9")
    if sos is None or eoi <= sos:
        return [], {"error": "no scan"}
    return [{"start": sos, "end": eoi, "algo": "jpeg-progressive" if progressive else "jpeg-baseline",
             "inner_ext": "", "key": None}], {"progressive": progressive}


def png_payload(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return [], {"error": "no PNG signature"}
    i, iv, meta = 8, [], {}
    while i + 8 <= len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]; t = data[i + 4:i + 8]
        if t == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", data[i + 8:i + 21])
            meta = {"width": w, "height": h, "bit_depth": bd, "color_type": ct, "interlace": il}
        if i + 12 + n > len(data):
            meta["truncated_chunk"] = t.decode("latin-1")
            break
        if t == b"IDAT" and n >= CFG["frag"]:
            iv.append({"start": i + 8, "end": i + 8 + n, "algo": "png-deflate", "inner_ext": "", "key": None})
        if t == b"IEND":
            break
        i += 12 + n
    return iv, meta


PDF_STREAM = re.compile(rb"stream\r?\n")


def pdf_payload(data):
    if b"/Encrypt" in data[-4096:] or re.search(rb"/Encrypt\s+\d+\s+\d+\s+R", data):
        return [], {"encrypted_pdf": True}
    iv = []
    for m in PDF_STREAM.finditer(data):
        if data[max(0, m.start() - 3):m.start()] == b"end":
            continue
        s = m.end()
        e = data.find(b"endstream", s)
        if e < 0:
            break
        e2 = e
        while e2 > s and data[e2 - 1:e2] in (b"\n", b"\r"):
            e2 -= 1
        if e2 - s >= CFG["frag"]:
            dic = data[max(0, m.start() - 600):m.start()]
            dic = dic[dic.rfind(b"obj") + 3:] if b"obj" in dic else dic
            f = re.findall(rb"/Filter\s*(\[[^\]]*\]|/\w+)", dic)
            filt = re.findall(rb"/(\w+)", f[-1]) if f else []
            filt = "+".join(x.decode() for x in filt) or "none"
            if filt == "none":
                continue
            iv.append({"start": s, "end": e2, "algo": f"pdf-{filt}", "inner_ext": "",
                       "key": "pdfstream:" + hashlib.sha1(data[s:e2]).hexdigest()})
    return iv, {}


MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}


def mp4_boxes(data, s, e, out, codecs):
    i = s
    while i + 8 <= e:
        size, t = struct.unpack(">I", data[i:i + 4])[0], data[i + 4:i + 8]
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack(">Q", data[i + 8:i + 16])[0], 16
        elif size == 0:
            size = e - i
        if size < hdr or i + size > e:
            break
        if t == b"mdat":
            out.append((i + hdr, i + size))
        elif t in MP4_CONTAINERS:
            mp4_boxes(data, i + hdr, i + size, out, codecs)
        elif t == b"stsd":
            j, cnt = i + hdr + 8, struct.unpack(">I", data[i + hdr + 4:i + hdr + 8])[0]
            for _ in range(cnt):
                es, et = struct.unpack(">I", data[j:j + 4])[0], data[j + 4:j + 8]
                codecs.append(et.decode("latin-1")); j += max(es, 8)
        i += size


def mp4_payload(data):
    out, codecs = [], []
    mp4_boxes(data, 0, len(data), out, codecs)
    video = [c for c in codecs if c in ("avc1", "avc3", "hvc1", "hev1", "mp4v", "av01", "vp09", "vp08", "s263")]
    algo = "mp4-" + (video[0] if video else "unknown")
    return [{"start": s, "end": e, "algo": algo, "inner_ext": "", "key": None} for s, e in out if e - s >= CFG["frag"]],\
        {"codecs": codecs, "video_codec": video[0] if video else None}


def outer_members(path):
    with zipfile.ZipFile(path) as z:
        for i in sorted(z.infolist(), key=lambda x: x.filename):
            if i.is_dir() or i.file_size == 0:
                continue
            yield i.filename, z


def inventory():
    sources, skipped = [], []
    for sub in CFG["subsets"]:
        fmt, kind, path = sub["format"], sub["kind"], Path(sub["path"])
        n0 = len(sources)
        for name, z in outer_members(path):
            ext = name.rsplit(".", 1)[-1].lower()
            if not re.match(r"\d{4}", Path(name).name):
                skipped.append((sub["name"], name, "not a numbered NapierOne sample (description file)")); continue
            if ext not in sub["exts"]:
                skipped.append((sub["name"], name, f"extension .{ext} not a sample of this subset")); continue
            data = z.read(name)
            rec = {"subset": sub["name"], "format": fmt, "name": name, "size": len(data),
                   "sha256": hashlib.sha256(data).hexdigest(), "crc_key": f"{len(data)}:{zlib.crc32(data) & 0xffffffff:08x}",
                   "seq": Path(name).name[:4],
                   "members": [], "meta": {}}
            try:
                if kind in ("zip", "docx", "xlsx"):
                    if data[:4] != b"PK\x03\x04":
                        why = "password-protected / OLE container" if data[:4] == b"\xd0\xcf\x11\xe0" else "not a ZIP container"
                        skipped.append((sub["name"], name, why)); continue
                    iv, rec["members"] = zip_payload(data)
                elif kind == "7z":
                    iv, rec["members"] = sevenz_payload(data, name)
                    rec["meta"]["method"] = iv[0].get("method")
                elif kind == "jpeg":
                    iv, rec["meta"] = jpeg_payload(data)
                elif kind == "png":
                    iv, rec["meta"] = png_payload(data)
                elif kind == "pdf":
                    iv, rec["meta"] = pdf_payload(data)
                    if rec["meta"].get("encrypted_pdf"):
                        skipped.append((sub["name"], name, "encrypted PDF")); continue
                elif kind == "mp4":
                    iv, rec["meta"] = mp4_payload(data)
                else:
                    raise ValueError(kind)
            except Exception as ex:
                skipped.append((sub["name"], name, f"parse error: {type(ex).__name__}: {ex}")); continue
            if kind == "zip":
                rec["folder"] = Path(name).name[:4]
            rec["intervals"] = iv
            rec["payload_bytes"] = int(sum(x["end"] - x["start"] for x in iv))
            sources.append(rec)
        log(f"{sub['name']:22s} {fmt:6s} sources={len(sources) - n0}")
    out = Path(CFG["work"]); out.mkdir(parents=True, exist_ok=True)
    pickle.dump({"sources": sources, "skipped": skipped}, open(out / "sources.pkl", "wb"))
    res = Path(CFG["results"]); res.mkdir(parents=True, exist_ok=True)
    with open(res / "sources.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subset", "format", "name", "size", "sha256", "payload_bytes", "n_intervals", "algos", "meta"])
        for r in sources:
            w.writerow([r["subset"], r["format"], r["name"], r["size"], r["sha256"], r["payload_bytes"], len(r["intervals"]),
                        "|".join(sorted({x["algo"] for x in r["intervals"]})), json.dumps(r["meta"])])
    with open(res / "skipped.csv", "w", newline="") as f:
        csv.writer(f).writerows([("subset", "name", "reason")] + skipped)
    log(f"sources {len(sources)}, skipped {len(skipped)} -> {res}/sources.csv, skipped.csv")


def split():
    S = pickle.load(open(Path(CFG["work"]) / "sources.pkl", "rb"))["sources"]
    parent = list(range(len(S)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    owner = {}
    for i, r in enumerate(S):
        keys = {"sha:" + r["sha256"], "crc:" + r["crc_key"]}
        if r["format"] in ("zip", "7z"):
            keys |= {f"crc:{m['size']}:{m['crc']}" for m in r["members"] if m["size"] > 0}
        if r.get("folder"):
            keys.add("folder:" + r["folder"])
        if r["format"] == "7z":
            keys.add("folder:" + Path(r["name"]).name[:4])
        for k in keys:
            if k in owner:
                union(i, owner[k])
            else:
                owner[k] = i
    comp = [find(i) for i in range(len(S))]
    old = json.loads(Path(CFG["old_manifest"]).read_text())
    old_split = {f: s for s, v in old["splits"].items() for f in v["folders"]}
    forced, conflicts = {}, []
    for i, r in enumerate(S):
        f = r.get("folder") or (Path(r["name"]).name[:4] if r["format"] == "7z" else None)
        if f in old_split:
            c = comp[i]
            if c in forced and forced[c] != old_split[f]:
                conflicts.append((c, forced[c], old_split[f]))
            forced.setdefault(c, old_split[f])
    fr = CFG["split_fractions"]
    fmts = sorted({r["format"] for r in S})
    cb = defaultdict(lambda: Counter())
    for i, r in enumerate(S):
        cb[comp[i]][r["format"]] += r["payload_bytes"]
    tot = Counter()
    for c in cb.values():
        tot.update(c)
    free = [c for c in cb if c not in forced]
    rng = np.random.default_rng(CFG["seed"])
    best = None
    for _ in range(CFG["split_tries"]):
        got = {s: Counter() for s in fr}
        asg = dict(forced)
        for c in forced:
            got[forced[c]].update(cb[c])
        for c in [free[j] for j in rng.permutation(len(free))]:

            s = max(fr, key=lambda s: sum((fr[s] * tot[f] - got[s][f]) / max(tot[f], 1) for f in cb[c]))
            asg[c] = s; got[s].update(cb[c])
        dev = max(abs(got[s][f] / max(tot[f], 1) - fr[s]) for s in fr for f in fmts)
        if best is None or dev < best[0]:
            best = (dev, asg, got)
    dev, asg, got = best
    split_of = {i: asg[comp[i]] for i in range(len(S))}
    sizes = Counter(comp)
    res = {"seed": CFG["seed"], "n_sources": len(S), "n_components": len(cb), "largest_components": sizes.most_common(5),
           "forced_components_from_deflate_baseline": len(forced), "forced_conflicts": conflicts,
           "max_byte_share_deviation": dev,
           "byte_share": {s: {f: round(got[s][f] / max(tot[f], 1), 4) for f in fmts} for s in fr},
           "sources_per_split": {s: dict(Counter(S[i]["format"] for i in split_of if split_of[i] == s)) for s in fr},
           "source_split": {S[i]["subset"] + "/" + S[i]["name"]: [split_of[i], int(comp[i])] for i in range(len(S))}}
    Path(CFG["results"], "split.json").write_text(json.dumps(res, indent=1))
    log(json.dumps({k: v for k, v in res.items() if k != "source_split"}, indent=1))


def encrypt(cipher, data, sha):
    from Crypto.Cipher import AES, ChaCha20
    from Crypto.Util.Padding import pad
    d = lambda what, n: hashlib.sha256(f"{CFG['seed']}|{sha}|{cipher}|{what}".encode()).digest()[:n]
    key, iv = d("key", 32), d("iv", 16)
    if cipher == "aes256cbc":
        return AES.new(key, AES.MODE_CBC, iv=iv).encrypt(pad(data, 16))
    if cipher == "aes256ctr":
        return AES.new(key, AES.MODE_CTR, nonce=iv[:8]).encrypt(data)
    return ChaCha20.new(key=key, nonce=iv[:12]).encrypt(data)


def interior(L):
    skip = max(CFG["interior_min_skip"], int(CFG["interior_skip_frac"] * L))
    return [{"start": skip, "end": L - skip}] if L - 2 * skip >= CFG["frag"] else []


def slots(intervals):
    F = CFG["frag"]
    return [((iv["end"] - iv["start"]) // F) for iv in intervals]


def pick(rng_seed, intervals, k):
    F = CFG["frag"]
    rng = np.random.default_rng(rng_seed)
    grid = []
    for j, iv in enumerate(intervals):
        n = (iv["end"] - iv["start"]) // F
        if n <= 0:
            continue
        shift = int(rng.integers(0, iv["end"] - iv["start"] - n * F + 1))
        grid += [(j, iv["start"] + shift + q * F) for q in range(n)]
    sel = rng.choice(len(grid), size=k, replace=False)
    return sorted(grid[t] for t in sel)


def entropy(x):
    c = np.bincount(x, minlength=256)
    p = c[c > 0] / x.size
    return float(-(p * np.log2(p)).sum())


def build():
    work, res = Path(CFG["work"]), Path(CFG["results"])
    S = pickle.load(open(work / "sources.pkl", "rb"))["sources"]
    sp = json.loads((res / "split.json").read_text())["source_split"]
    for r in S:
        r["split"], r["component"] = sp[r["subset"] + "/" + r["name"]]

    order = {"train": 0, "val": 1, "test": 2}
    key_owner = {}
    for r in S:
        for iv in r["intervals"]:
            if iv.get("key"):
                k = iv["key"]
                if k not in key_owner or order[r["split"]] < order[key_owner[k]]:
                    key_owner[k] = r["split"]
    dedup = Counter()
    seen_in_split = defaultdict(set)
    for r in S:
        keep = []
        for iv in r["intervals"]:
            k = iv.get("key")
            if k and key_owner[k] != r["split"]:
                dedup[(r["format"], r["split"], "other_split")] += 1; continue
            if k and k in seen_in_split[r["split"]]:
                dedup[(r["format"], r["split"], "same_split_duplicate")] += 1; continue
            if k:
                seen_in_split[r["split"]].add(k)
            keep.append(iv)
        r["intervals"] = keep
    F, fmts = CFG["frag"], sorted({r["format"] for r in S})
    plan = defaultdict(list)
    counts, reductions = {}, []
    for f in fmts:
        for s in ("train", "val", "test"):
            src = [i for i, r in enumerate(S) if r["format"] == f and r["split"] == s]
            target = CFG["per_format"][s]
            cap = max(1, int(np.ceil(CFG["max_source_share"][s] * target)))

            lens = [S[i]["payload_bytes"] for i in src]
            sl = [sum(slots(S[i]["intervals"])) for i in src]
            q = allocate(lens, sl, cap, target) if src else []
            n_leg = int(sum(q))

            elen = [((S[i]["size"] // 16) + 1) * 16 for i in src]
            esl = [sum(slots(interior(L))) for L in elen]
            qe = allocate(elen, esl, cap, n_leg) if src else []
            n = min(n_leg, int(sum(qe)))
            if n < n_leg:
                q = allocate(lens, sl, cap, n); qe = allocate(elen, esl, cap, n)
            if n < target:
                reductions.append(f"{f}/{s}: target {target} -> {n} (sources={len(src)}, per-source cap={cap})")
            for i, k in zip(src, q):
                if k:
                    plan[(s, f)].append((i, "payload", None, pick(seed_from(CFG["seed"], S[i]["sha256"], "payload"), S[i]["intervals"], int(k))))
            for i, k, L in zip(src, qe, elen):
                if k:
                    off = pick(seed_from(CFG["seed"], S[i]["sha256"], "enc"), interior(L), int(k))
                    plan[(s, f)].append((i, "ciphertext", "aes256cbc", off))
                    if s == "test":
                        for c in CFG["heldout_ciphers"]:
                            plan[(f"test_{c}", f)].append((i, "ciphertext", c, pick(
                                seed_from(CFG["seed"], S[i]["sha256"], "enc", c), interior(S[i]["size"]), int(k))))
            if s == "test":
                isl = [sum(slots(interior(S[i]["size"]))) for i in src]
                qi = allocate([S[i]["size"] for i in src], isl, cap, n)
                for i, k in zip(src, qi):
                    if k:
                        plan[("test_interior", f)].append((i, "interior", None, pick(seed_from(CFG["seed"], S[i]["sha256"], "interior"), interior(S[i]["size"]), int(k))))
            counts[f"{f}/{s}"] = {"legit": n, "enc": n, "sources": len(src),
                                  "sources_used": int(sum(1 for k in q if k)) if src else 0}

    by_source = defaultdict(list)
    for (setname, f), items in plan.items():
        for i, region, cipher, offs in items:
            by_source[i].append((setname, region, cipher, offs))
    rows, frags = defaultdict(list), defaultdict(list)
    subsets = {sub["name"]: sub for sub in CFG["subsets"]}
    fid = 0
    for subname in subsets:
        idxs = [i for i in by_source if S[i]["subset"] == subname]
        if not idxs:
            continue
        with zipfile.ZipFile(subsets[subname]["path"]) as z:
            for i in sorted(idxs):
                r = S[i]
                data = z.read(r["name"])
                assert hashlib.sha256(data).hexdigest() == r["sha256"]
                cache = {}
                for setname, region, cipher, offs in by_source[i]:
                    if region == "ciphertext":
                        if cipher not in cache:
                            cache[cipher] = encrypt(cipher, data, r["sha256"])
                        buf, ivs = cache[cipher], interior(len(cache[cipher]))
                    elif region == "interior":
                        buf, ivs = data, interior(len(data))
                    else:
                        buf, ivs = data, r["intervals"]
                    for j, o in offs:
                        x = np.frombuffer(buf[o:o + F], dtype=np.uint8).copy()
                        assert x.size == F and ivs[j]["start"] <= o and o + F <= ivs[j]["end"]
                        if r["format"] == "7z" and region == "payload":
                            assert SIG_7Z not in x.tobytes()
                        iv = ivs[j] if region == "payload" else {}
                        label = 1 if region == "ciphertext" else 0
                        algo = cipher if label else (iv.get("algo") or "interior")
                        frags[setname].append(x)
                        rows[setname].append([fid, label, r["format"], algo, region, cipher or "", iv.get("inner_ext", ""),
                                              r["meta"].get("video_codec") or "", r["subset"], r["name"], r["sha256"],
                                              r["component"], r["split"], o, round(entropy(x), 5)])
                        fid += 1
        log(f"cut {subname}")


    seen, removed = {}, []
    for setname in ["train", "val", "test", "test_interior", "test_aes256ctr", "test_chacha20"]:
        sp = setname.split("_")[0]
        drop = set()
        for j, x in enumerate(frags[setname]):
            h = hashlib.blake2b(x.tobytes(), digest_size=16).digest()
            if h in seen and seen[h] != sp:
                drop.add(j)
                removed.append({"set": setname, "fragment_id": rows[setname][j][0], "format": rows[setname][j][2],
                                "entropy": rows[setname][j][-1], "duplicate_of_split": seen[h]})
            else:
                seen.setdefault(h, sp)
        if setname in ("val", "test"):
            rng = np.random.default_rng(seed_from(CFG["seed"], "dedup", setname))
            for fm, k in Counter(rows[setname][j][2] for j in drop if rows[setname][j][1] == 0).items():
                enc = [j for j, r in enumerate(rows[setname]) if r[1] == 1 and r[2] == fm and j not in drop]
                drop |= set(int(t) for t in rng.choice(enc, k, replace=False))
        if drop:
            frags[setname] = [x for j, x in enumerate(frags[setname]) if j not in drop]
            rows[setname] = [r for j, r in enumerate(rows[setname]) if j not in drop]
    out = work / "task"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["fragment_id", "label", "format", "algo", "region", "cipher", "inner_ext", "video_codec", "subset",
            "source_name", "source_sha256", "component", "split", "offset", "entropy"]
    sel = {"frag": F, "cols": cols, "counts": counts, "reductions": reductions, "cross_split_duplicate_fragments_removed": removed,
           "dedup_intervals_dropped": {"/".join(k): v for k, v in dedup.items()}, "sets": {}}
    for setname in sorted(frags):
        X = np.stack(frags[setname])
        np.save(out / f"{setname}.npy", X)
        with open(out / f"{setname}_index.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(cols); w.writerows(rows[setname])
        lab = Counter(r[1] for r in rows[setname]); byf = Counter((r[2], r[1]) for r in rows[setname])
        sel["sets"][setname] = {"n": len(X), "class_counts": {str(k): v for k, v in sorted(lab.items())},
                                "per_format": {f"{a}/{b}": v for (a, b), v in sorted(byf.items())},
                                "sha256": hashlib.sha256(open(out / f"{setname}.npy", "rb").read()).hexdigest()}
        log(f"{setname:16s} N={len(X):7d} classes={dict(lab)}")
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    (res / "build_summary.json").write_text(json.dumps({k: v for k, v in sel.items()}, indent=1))


def main():
    global CFG
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inventory", "split", "build"])
    ap.add_argument("--config", default="configs/unified.yaml")
    a = ap.parse_args()
    CFG = yaml.safe_load(open(a.config))
    {"inventory": inventory, "split": split, "build": build}[a.step]()


if __name__ == "__main__":
    main()
