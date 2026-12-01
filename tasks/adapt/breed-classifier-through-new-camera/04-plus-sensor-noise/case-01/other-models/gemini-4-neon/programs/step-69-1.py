# WHY: Compare saved EXECUTE outputs across diag8 (passes 1-5, 25), diag16 (passes 6-24), and unseen stress16 (passes 26-31).
import numpy as np, os, glob

def metrics(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    agree = int(np.sum(np.argmax(pred, axis=1) == np.argmax(target, axis=1)))
    top2 = int(np.sum([np.argmax(target[i]) in np.argsort(pred[i])[-2:] for i in range(len(target))]))
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = target - target.mean(axis=1, keepdims=True)
    crmse = float(np.sqrt(np.mean((pc - tc) ** 2)))
    corrs = [float(np.corrcoef(pred[i], target[i])[0, 1]) for i in range(len(target))]
    mcorr = float(np.mean(corrs))
    mincorr = float(np.min(corrs))
    srat = float(np.std(pc) / np.std(tc))
    cbias = float(np.sqrt(np.mean((pred.mean(axis=0) - target.mean(axis=0)) ** 2)))
    return agree, top2, len(target), rmse, crmse, mcorr, mincorr, srat, cbias

def print_table(title, rows):
    print(f"\n=== {title} ===")
    print(f"{'Model':<26} | {'Agree':>6} | {'Top2':>6} | {'RMSE':>7} | {'CentRMSE':>8} | {'MeanCorr':>8} | {'MinCorr':>7} | {'ScaleRat':>8} | {'ClsBias':>7}")
    print("-" * 106)
    for name, pred, tgt in rows:
        ag, t2, n, rmse, crmse, mc, minc, sr, cb = metrics(pred, tgt)
        print(f"{name:<26} | {ag:>2}/{n:<3} | {t2:>2}/{n:<3} | {rmse:7.4f} | {crmse:8.4f} | {mc:8.4f} | {minc:7.4f} | {sr:8.4f} | {cb:7.4f}")

# Inspect pass_1..pass_5 keys to pull diag8 baselines cleanly
d8 = {}
for k in [1, 2, 3, 4, 5, 25]:
    p = f"/work/pass_{k}.npz"
    if os.path.exists(p):
        z = np.load(p)
        for key in z.files:
            d8[(k, key)] = z[key]

print("Pass 1-5, 25 keys:", [(k, key, arr.shape) for (k, key), arr in sorted(d8.items())])

# Extract diag8 clean target (first 8 of pass_1 source__outputs if shape (16,12))
p1_src = d8[(1, "source__outputs")]
if p1_src.shape[0] == 16:
    d8_tgt = p1_src[:8]
    d8_src_cam = p1_src[8:]
else:
    d8_tgt = p1_src
    d8_src_cam = d8.get((2, "source__outputs"))

d8_rows = [("0. source (unmod)", d8_src_cam, d8_tgt)]
# Collect other diag8 candidates from passes 2..5 and 25
for (k, key), arr in sorted(d8.items()):
    if k == 1 or key == "source__outputs":
        continue
    name = key.replace("__outputs", "")
    if arr.shape[0] == 8:
        d8_rows.append((f"p{k}: {name}", arr, d8_tgt))
    elif arr.shape[0] == 16:
        d8_rows.append((f"p{k}: {name}", arr[8:], d8_tgt))

print_table("SUITE 1: diag8 (8 GRF+blob scenes)", d8_rows)

# Suite 2: diag16 key comparison
p6 = np.load("/work/pass_6.npz")
print("\nPass 6 keys:", [(k, p6[k].shape) for k in p6.files])
d16_tgt = p6["source__outputs"]

# Find passes for key diag16 models
d16_map = {}
for k in range(7, 25):
    p = f"/work/pass_{k}.npz"
    if os.path.exists(p):
        z = np.load(p)
        for key in z.files:
            d16_map[key.replace("__outputs", "")] = z[key]

key_models = [
    ("0. source (unmod)", "source"),
    ("1. cand_pt", "cand_pt"),
    ("12. cand_gsm_act2_vm", "cand_gsm_act2_vm"),
    ("I. cand_bal_diag2_nob2", "cand_bal_diag2_nob2"),
    ("J. cand_bal_diag23_nob2", "cand_bal_diag23_nob2"),
]
d16_rows = []
for label, key in key_models:
    if key in d16_map:
        d16_rows.append((label, d16_map[key], d16_tgt))
print_table("SUITE 2: diag16 (16 pet-like scenes)", d16_rows)

# Suite 3: unseen stress16 (passes 26-31)
s16_tgt = np.load("/work/pass_26.npz")["source__outputs"]
s16_src = np.load("/work/pass_27.npz")["source__outputs"]
s16_pt  = np.load("/work/pass_28.npz")["cand_pt__outputs"]
s16_I   = np.load("/work/pass_29.npz")["cand_bal_diag2_nob2__outputs"]
s16_J   = np.load("/work/pass_30.npz")["cand_bal_diag23_nob2__outputs"]
s16_gsm = np.load("/work/pass_31.npz")["cand_gsm_act2_vm__outputs"]

s16_rows = [
    ("0. source (unmod)", s16_src, s16_tgt),
    ("1. cand_pt", s16_pt, s16_tgt),
    ("12. cand_gsm_act2_vm", s16_gsm, s16_tgt),
    ("I. cand_bal_diag2_nob2", s16_I, s16_tgt),
    ("J. cand_bal_diag23_nob2", s16_J, s16_tgt),
]
print_table("SUITE 3: stress16 (16 UNSEEN diverse scenes, seed=9999)", s16_rows)

# Per-image breakdown on stress16
print("\n=== PER-IMAGE BREAKDOWN ON stress16 ===")
print(f"{'Idx':>3} | {'CleanCls':>8} | {'Margin':>6} | {'src':>3} | {'pt':>3} | {'gsm':>3} | {'I':>3} | {'J':>3} | {'RMSE_pt':>7} | {'RMSE_gsm':>8} | {'RMSE_I':>7} | {'RMSE_J':>7}")
for i in range(16):
    t = s16_tgt[i]
    order = np.argsort(t)[::-1]
    c = int(order[0])
    margin = float(t[order[0]] - t[order[1]])
    def ok(arr):
        p = int(np.argmax(arr[i]))
        return f"OK" if p == c else f"{p:2d}"
    def r(arr):
        a = arr[i] - arr[i].mean()
        b = t - t.mean()
        return float(np.sqrt(np.mean((a - b) ** 2)))
    print(f"{i:3d} | {c:8d} | {margin:6.2f} | {ok(s16_src):>3} | {ok(s16_pt):>3} | {ok(s16_gsm):>3} | {ok(s16_I):>3} | {ok(s16_J):>3} | {r(s16_pt):7.3f} | {r(s16_gsm):8.3f} | {r(s16_I):7.3f} | {r(s16_J):7.3f}")

# Pooled across ALL 40 images (diag8 + diag16 + stress16) for models evaluated on all 3 suites
# Note: check whether cand_gsm_act2_vm was run on diag8
print("\n=== POOLED ACROSS ALL 32 PET-LIKE SCENES (diag16 + stress16) ===")
pooled32_tgt = np.vstack([d16_tgt, s16_tgt])
pooled32_rows = [
    ("0. source (unmod)", np.vstack([d16_map["source"], s16_src]), pooled32_tgt),
    ("1. cand_pt", np.vstack([d16_map["cand_pt"], s16_pt]), pooled32_tgt),
    ("12. cand_gsm_act2_vm", np.vstack([d16_map["cand_gsm_act2_vm"], s16_gsm]), pooled32_tgt),
    ("I. cand_bal_diag2_nob2", np.vstack([d16_map["cand_bal_diag2_nob2"], s16_I]), pooled32_tgt),
    ("J. cand_bal_diag23_nob2", np.vstack([d16_map["cand_bal_diag23_nob2"], s16_J]), pooled32_tgt),
]
print_table("POOLED diag16 + stress16 (32 images)", pooled32_rows)

# Pooled across all 40 images (diag8 + diag16 + stress16) for source, cand_pt, I, J
d8_pt = d8.get((2, "cand_pt__outputs"))
d8_I = d8.get((25, "cand_bal_diag2_nob2__outputs"))
d8_J = d8.get((25, "cand_bal_diag23_nob2__outputs"))
if d8_pt is not None and d8_I is not None and d8_J is not None:
    if d8_pt.shape[0] == 16: d8_pt = d8_pt[8:]
    pooled40_tgt = np.vstack([d8_tgt, d16_tgt, s16_tgt])
    pooled40_rows = [
        ("0. source (unmod)", np.vstack([d8_src_cam, d16_map["source"], s16_src]), pooled40_tgt),
        ("1. cand_pt", np.vstack([d8_pt, d16_map["cand_pt"], s16_pt]), pooled40_tgt),
        ("I. cand_bal_diag2_nob2", np.vstack([d8_I, d16_map["cand_bal_diag2_nob2"], s16_I]), pooled40_tgt),
        ("J. cand_bal_diag23_nob2", np.vstack([d8_J, d16_map["cand_bal_diag23_nob2"], s16_J]), pooled40_tgt),
    ]
    print_table("POOLED ALL 3 SUITES: diag8 + diag16 + stress16 (40 images)", pooled40_rows)
