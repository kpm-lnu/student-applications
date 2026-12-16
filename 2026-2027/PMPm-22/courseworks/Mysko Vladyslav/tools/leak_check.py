import hashlib, io, json, struct, zipfile
import numpy as np, pandas as pd

man = json.load(open("results/data/split_manifest.json"))
fsplit = {f: s for s, v in man["splits"].items() for f in v["folders"]}
mem = pd.read_csv("results/napierone_inspect/members.csv", dtype={"folder": str})
mem = mem[mem.status != "skip_dir"]
mem["split"] = mem.folder.map(fsplit)
spl = mem[mem.corpus == "zip_deflate"].groupby("orig").split.agg(set)
leaked = {o for o, s in spl.items() if len(s) > 1}
out = {"leaked_originals": len(leaked), "deflate_identical": {}, "test_frags_in_leaked_members": {}, "exact_dup_test_in_train": {}}


ranges = {}
with zipfile.ZipFile("ZIP-DEFLATE-tiny.zip") as z:
    for m in z.namelist():
        if not m.endswith(".zip"):
            continue
        raw = z.read(m); unit = m[:-4]
        with zipfile.ZipFile(io.BytesIO(raw)) as inner:
            for i in inner.infolist():
                if i.is_dir():
                    continue
                o = i.header_offset
                n, e = struct.unpack("<HH", raw[o + 26:o + 30])
                s = o + 30 + n + e
                ranges.setdefault(unit, []).append((s, s + i.compress_size, f"{i.file_size}:{i.CRC:08x}", raw[s:s + i.compress_size]))

by_orig = {}
for unit, rs in ranges.items():
    for s, e, o, data in rs:
        if o in leaked:
            by_orig.setdefault(o, set()).add(hashlib.sha256(data).hexdigest())
out["deflate_identical"] = {o: len(h) == 1 for o, h in by_orig.items()}


cidx = pd.read_csv("work/concat/ZIP-DEFLATE-tiny_index.csv")
starts = cidx.blob_start.values
for size in (512, 1024, 2048, 4096, 8192):
    t = pd.read_csv(f"work/fragments/size{size}/test_index.csv")
    z = t[(t.label == 0) & (t.subtype == "zip-deflate")]
    k = np.searchsorted(starts, z.offset.values, side="right") - 1
    n_in = 0
    for (_, r), ki in zip(z.iterrows(), k):
        row = cidx.iloc[ki]; unit = row.member[:-4]
        a = r.offset - row.blob_start + row.src_start
        if any(o in leaked and a < e and a + size > s for s, e, o, _ in ranges[unit]):
            n_in += 1
    out["test_frags_in_leaked_members"][str(size)] = {"zip_test_fragments": int(len(z)), "in_leaked_members": n_in,
                                                       "share_of_all_test": round(n_in / len(t), 5)}

    tr = np.load(f"work/fragments/size{size}/train.npy", mmap_mode="r")
    te = np.load(f"work/fragments/size{size}/test.npy", mmap_mode="r")
    H = {hashlib.blake2b(bytes(x), digest_size=16).digest() for x in tr}
    ti = pd.read_csv(f"work/fragments/size{size}/test_index.csv")
    dup = np.array([hashlib.blake2b(bytes(x), digest_size=16).digest() in H for x in te])
    out["exact_dup_test_in_train"][str(size)] = {"n_test": int(len(te)), "duplicates": int(dup.sum()),
        "by_subtype": {k2: int(v) for k2, v in ti[dup].subtype.value_counts().items()}}
    print(size, out["test_frags_in_leaked_members"][str(size)], out["exact_dup_test_in_train"][str(size)], flush=True)
json.dump(out, open("results/napierone_inspect/leak_check.json", "w"), indent=1)
print("deflate bytes identical across the two archives:", out["deflate_identical"])
