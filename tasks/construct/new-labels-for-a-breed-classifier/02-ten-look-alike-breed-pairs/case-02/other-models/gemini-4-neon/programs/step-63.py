# WHY: Compare cand_bal_lda_T10_o0 (Passes 28-30) against Naive Mean and our uncalibrated sp8sh candidates across all 48 probes (Pass 1, Pass 2, Pass 16), including per-class RMSE and sign-balance audit.
import numpy as np

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
def rc(M): return M - M.mean(axis=1, keepdims=True)
def softmax(Z):
    e = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def kl(P, Q): return np.mean(np.sum(P * np.log(np.maximum(P, 1e-15)/np.maximum(Q, 1e-15)), axis=1))

def load_targets(src_file):
    z = np.load(src_file)["source__outputs"]
    zn, zm, zl1, zl15, zl2, um = [np.zeros((16, 10)) for _ in range(6)]
    for c, (a, b) in enumerate(pairs):
        za, zb = z[:, a], z[:, b]
        zn[:, c] = 0.5 * (za + zb)
        zm[:, c] = np.maximum(za, zb)
        u = 0.5 * (za - zb)
        um[:, c] = u
        zl1[:, c]  = zn[:, c] + np.abs(u) + np.log1p(np.exp(-2.0 * np.abs(u)))
        zl15[:, c] = zn[:, c] + 1.5 * (np.abs(u/1.5) + np.log1p(np.exp(-2.0 * np.abs(u/1.5))))
        zl2[:, c]  = zn[:, c] + 2.0 * (np.abs(u/2.0) + np.log1p(np.exp(-2.0 * np.abs(u/2.0))))
    return zn, zm, zl1, zl15, zl2, um

suites = [
    ("Pass1 (blobs/cols)", "/work/pass_1.npz",  {"sp8sh_T10_o0": "/work/pass_27.npz", "sp8sh_T10_o3": "/work/pass_25.npz", "sp8sh_T05_o3": "/work/pass_23.npz", "bal_lda_T10_o0": "/work/pass_28.npz"}),
    ("Pass2 (BN-natural)", "/work/pass_2.npz",  {"sp8sh_T10_o0": "/work/pass_26.npz", "sp8sh_T10_o3": "/work/pass_24.npz", "sp8sh_T05_o3": "/work/pass_22.npz", "bal_lda_T10_o0": "/work/pass_29.npz"}),
    ("Pass16 (pet-arch)",  "/work/pass_16.npz", {"sp8sh_T10_o0": "/work/pass_17.npz", "sp8sh_T10_o3": "/work/pass_18.npz", "sp8sh_T05_o3": "/work/pass_20.npz", "bal_lda_T10_o0": "/work/pass_30.npz"}),
]
key_map = {
    "sp8sh_T10_o0":   "cand_ref_sp8sh_T10_o0__outputs",
    "sp8sh_T10_o3":   "cand_ref_sp8sh_l15_o3__outputs",
    "sp8sh_T05_o3":   "cand_ref_sp8sh_T05_o3__outputs",
    "bal_lda_T10_o0": "cand_bal_lda_T10_o0__outputs",
}
models = ["Naive mean", "sp8sh_T10_o0", "sp8sh_T10_o3", "sp8sh_T05_o3", "bal_lda_T10_o0"]

all_zn, all_zm, all_zl1, all_zl15, all_zl2, all_um = [], [], [], [], [], []
all_Z = {nm: [] for nm in models}

for sname, sfile, cmap in suites:
    zn, zm, zl1, zl15, zl2, um = load_targets(sfile)
    all_zn.append(zn); all_zm.append(zm); all_zl1.append(zl1); all_zl15.append(zl15); all_zl2.append(zl2); all_um.append(um)
    all_Z["Naive mean"].append(zn)
    print(f"\n=== {sname} ===")
    for nm in models:
        Z = zn if nm == "Naive mean" else np.load(cmap[nm])[key_map[nm]]
        if nm != "Naive mean":
            all_Z[nm].append(Z)
        Zc = rc(Z)
        print(f"  {nm:15s} | RMSE(max)={np.sqrt(np.mean((Zc-rc(zm))**2)):.4f} RMSE(lse)={np.sqrt(np.mean((Zc-rc(zl1))**2)):.4f} KL1={kl(softmax(zl1),softmax(Z)):.4f} KL15={kl(softmax(zl15/1.5),softmax(Z/1.5)):.4f} KL2={kl(softmax(zl2/2),softmax(Z/2)):.4f} | t1_max={(np.argmax(Zc,1)==np.argmax(zm,1)).sum():2d}/16 t1_lse={(np.argmax(Zc,1)==np.argmax(zl1,1)).sum():2d}/16")

zn = np.vstack(all_zn); zm = np.vstack(all_zm); zl1 = np.vstack(all_zl1); zl15 = np.vstack(all_zl15); zl2 = np.vstack(all_zl2); um = np.vstack(all_um)
print("\n================ COMBINED ALL 48 PROBES ================")
for nm in models:
    Z = np.vstack(all_Z[nm]); Zc = rc(Z)
    print(f"  {nm:15s} | RMSE(max)={np.sqrt(np.mean((Zc-rc(zm))**2)):.4f} RMSE(lse)={np.sqrt(np.mean((Zc-rc(zl1))**2)):.4f} RMSE(T15)={np.sqrt(np.mean((Zc-rc(zl15))**2)):.4f} | KL1={kl(softmax(zl1),softmax(Z)):.4f} KL15={kl(softmax(zl15/1.5),softmax(Z/1.5)):.4f} KL2={kl(softmax(zl2/2),softmax(Z/2)):.4f} | t1_max={(np.argmax(Zc,1)==np.argmax(zm,1)).sum():2d}/48 t1_lse={(np.argmax(Zc,1)==np.argmax(zl1,1)).sum():2d}/48")

print("\n=== Combined 48-probe Sign Balance ===")
pb = um > 1.0; nb = um < -1.0
for nm in models:
    err = rc(np.vstack(all_Z[nm])) - rc(zl1)
    print(f"  {nm:15s} | u > +1 ({pb.sum():3d}): RMSE={np.sqrt(np.mean(err[pb]**2)):.3f} (bias={err[pb].mean():+.3f}) | u < -1 ({nb.sum():3d}): RMSE={np.sqrt(np.mean(err[nb]**2)):.3f} (bias={err[nb].mean():+.3f})")

print("\n=== Combined 48-probe Per-Class RMSE vs logsumexp ===")
for c, (a, b) in enumerate(pairs):
    row = f"  C{c} ({a:2d},{b:2d}): "
    for nm in ["Naive mean", "sp8sh_T10_o0", "sp8sh_T05_o3", "bal_lda_T10_o0"]:
        e = (rc(np.vstack(all_Z[nm])) - rc(zl1))[:, c]
        row += f"{nm[:12]}={np.sqrt(np.mean(e**2)):.3f}  "
    print(row)
