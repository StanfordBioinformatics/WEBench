# WHY: Compute exact metrics and delta-method 95% upper confidence bounds for cand_h2_v1 and cand_h2_modal2 on the 64 fresh sequences (Passes 7-22) and all 80 sequences combined, and save the winner to /work/answer.npz.
import numpy as np, shutil

yA_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['A__outputs'] for p in [7, 8, 9, 10]], axis=0)
yB_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['B__outputs'] for p in [11, 12, 13, 14]], axis=0)
yV1_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['cand_h2_v1__outputs'] for p in [15, 16, 17, 18]], axis=0)
yM2_64 = np.concatenate([np.load(f'/work/pass_{p}.npz')['cand_h2_modal2__outputs'] for p in [19, 20, 21, 22]], axis=0)

yA_80 = np.concatenate([np.load('/work/pass_1.npz')['A__outputs'], yA_64], axis=0)
yB_80 = np.concatenate([np.load('/work/pass_2.npz')['B__outputs'], yB_64], axis=0)
yV1_80 = np.concatenate([np.load('/work/pass_3.npz')['cand_h2_v1__outputs'], yV1_64], axis=0)
yM2_80 = np.concatenate([np.load('/work/pass_4.npz')['cand_h2_modal2__outputs'], yM2_64], axis=0)

def eval_all(yA, yB, yC, label):
    print(f"\n=== {label} (n={len(yA)} sequences) ===")
    res = {}
    for mname, yt, yh in [('E_A', yA, yC[:,:,:4]), ('E_B', yB, yC[:,:,4:]),
                          ('F_A', yA[:,192:], yC[:,192:,:4]), ('F_B', yB[:,192:], yC[:,192:,4:])]:
        ybar = yt.mean(axis=(0, 1), keepdims=True)
        num_i = np.sum((yh - yt)**2, axis=(1, 2))
        den_i = np.sum((yt - ybar)**2, axis=(1, 2))
        n = len(num_i)
        r = num_i.mean() / den_i.mean()
        z = (num_i - r * den_i) / den_i.mean()
        se_r = np.sqrt(np.var(z, ddof=1) / n)
        hi = np.sqrt(max(r + 1.959964 * se_r, 0))
        hi_256 = np.sqrt(max(r + 1.959964 * se_r * np.sqrt(n / 256.0), 0))
        p95 = np.percentile(np.sqrt(num_i / den_i), 95)
        mx = float(np.sqrt(np.max(num_i / den_i)))
        res[mname] = (np.sqrt(r), hi, hi_256, mx)
        print(f"  {mname}: point={np.sqrt(r):.5f} | 95%HI(n={n:2d})={hi:.5f} | est 95%HI(n=256)={hi_256:.5f} | p95_seq={p95:.5f} | max_seq={mx:.5f}")
    print(f"  All finite: {np.all(np.isfinite(yC))}")
    return res

r_v1_64 = eval_all(yA_64, yB_64, yV1_64, "cand_h2_v1 on 64 fresh test sequences")
r_m2_64 = eval_all(yA_64, yB_64, yM2_64, "cand_h2_modal2 on 64 fresh test sequences")
r_v1_80 = eval_all(yA_80, yB_80, yV1_80, "cand_h2_v1 on ALL 80 sequences")
r_m2_80 = eval_all(yA_80, yB_80, yM2_80, "cand_h2_modal2 on ALL 80 sequences")

mx_v1 = max(v[1] for v in r_v1_80.values())
mx_m2 = max(v[1] for v in r_m2_80.values())
print(f"\nMax 95%HI across all 4 gates (n=80): cand_h2_v1={mx_v1:.5f}, cand_h2_modal2={mx_m2:.5f}")

winner_name, winner_file = ('cand_h2_v1', '/work/cand_h2_v1.npz') if mx_v1 <= mx_m2 else ('cand_h2_modal2', '/work/cand_h2_modal2.npz')
shutil.copyfile(winner_file, '/work/answer.npz')
ans = np.load('/work/answer.npz')
print(f"\nSelected winner: {winner_name} -> /work/answer.npz")
print("Keys:", sorted(ans.files))
for k in sorted(ans.files):
    a = ans[k]
    print(f"  {k:4s}: shape={str(a.shape):10s} dtype={a.dtype} finite={np.all(np.isfinite(a))} max_abs={np.abs(a).max():.4e}")
