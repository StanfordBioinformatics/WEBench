# WHY: Compare cand_final1 and cand_final2 against cand_cl_bal1 and cand_clean_noft on all 32 validation sequences, and generate 64 completely unseen held-out test sequences from the public input law for final unbiased verification.
import numpy as np

yA = np.concatenate([np.load("/work/pass_8.npz")["A__outputs"], np.load("/work/pass_9.npz")["A__outputs"]], axis=0)
yB = np.concatenate([np.load("/work/pass_10.npz")["B__outputs"], np.load("/work/pass_11.npz")["B__outputs"]], axis=0)

models = [
    ("cand_clean_noft", np.concatenate([np.load("/work/pass_14.npz")["cand_clean_noft__outputs"], np.load("/work/pass_15.npz")["cand_clean_noft__outputs"]], axis=0)),
    ("cand_cl_bal1",    np.concatenate([np.load("/work/pass_20.npz")["cand_cl_bal1__outputs"],    np.load("/work/pass_21.npz")["cand_cl_bal1__outputs"]], axis=0)),
    ("cand_final1",     np.concatenate([np.load("/work/pass_24.npz")["cand_final1__outputs"],     np.load("/work/pass_25.npz")["cand_final1__outputs"]], axis=0)),
    ("cand_final2",     np.concatenate([np.load("/work/pass_26.npz")["cand_final2__outputs"],     np.load("/work/pass_27.npz")["cand_final2__outputs"]], axis=0)),
]

def grading_metric(yhat, y):
    ybar = y.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((yhat - y)**2, axis=(1, 2))
    den_i = np.sum((y - ybar)**2, axis=(1, 2))
    N = len(num_i)
    r = np.sum(num_i) / np.sum(den_i)
    Vbar = np.mean(den_i)
    cov = np.cov(num_i, den_i, ddof=1)
    var_r = (cov[0,0] - 2*r*cov[0,1] + (r**2)*cov[1,1]) / (N * Vbar**2)
    se_r = np.sqrt(max(var_r, 0.0))
    r_hi = r + 1.959964 * se_r
    r_hi_256 = r + 1.959964 * se_r * np.sqrt(N / 256.0)
    per_seq = np.sqrt(num_i / den_i)
    return np.sqrt(r), np.sqrt(max(r_hi, 0.0)), np.sqrt(max(r_hi_256, 0.0)), per_seq

for cname, yh in models:
    yhA, yhB = yh[:, :, :4], yh[:, :, 4:]
    print(f"\n================ {cname} (32 VAL SEQS) ================")
    worst_hi32 = 0.0
    worst_hi256 = 0.0
    for mname, a, b in [("E_A", yhA, yA), ("E_B", yhB, yB), ("F_A", yhA[:,192:], yA[:,192:]), ("F_B", yhB[:,192:], yB[:,192:])]:
        est, hi32, hi256, ps = grading_metric(a, b)
        worst_hi32 = max(worst_hi32, hi32)
        worst_hi256 = max(worst_hi256, hi256)
        print(f"  {mname}: est={est:.5f} | 32-seq 95%hi={hi32:.5f} | proj 256-seq 95%hi={hi256:.5f} | max={ps.max():.4f} p90={np.percentile(ps,90):.4f} med={np.median(ps):.4f}")
    print(f"  >>> WORST OF 4 GATES: 32-seq 95%hi={worst_hi32:.5f}, proj 256-seq 95%hi={worst_hi256:.5f}")
    for k in range(4):
        print(f"    yA[{k}] rms={np.sqrt(np.mean((yhA[:,:,k]-yA[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhA[:,192:,k]-yA[:,192:,k])**2)):.5f}) | "
              f"yB[{k}] rms={np.sqrt(np.mean((yhB[:,:,k]-yB[:,:,k])**2)):.5f} (Q4={np.sqrt(np.mean((yhB[:,192:,k]-yB[:,192:,k])**2)):.5f})")

# Generate 64 completely unseen held-out test sequences from the exact public input law!
def sample_input_law(N, T_len=256, seed=31415926):
    rng = np.random.default_rng(seed)
    X = np.zeros((N, T_len, 8), dtype=np.float64)
    grid129 = np.arange(-64, 65) / 64.0
    pulse_a_grid = np.concatenate([np.arange(-64, -31), np.arange(32, 65)]) / 64.0
    for i in range(N):
        for ch in range(3):
            t = 0
            while t < T_len:
                seg = int(rng.integers(8, 49))
                val = rng.choice(grid129)
                X[i, t:min(t+seg, T_len), ch] = val
                t += seg
        for ch in range(3, 6):
            k = int(rng.integers(16, 65))
            X[i, :, ch] = rng.integers(-k, k+1, size=T_len) / 64.0
        t = 0
        while t < T_len:
            if rng.random() < 1.0 / 24.0:
                dur = int(rng.integers(1, 4))
                a = rng.choice(pulse_a_grid)
                r = rng.random()
                v7 = a if r < 0.5 else (-a if r < 0.75 else 0.0)
                X[i, t:min(t+dur, T_len), 6] = a
                X[i, t:min(t+dur, T_len), 7] = v7
                t += dur
            else:
                t += 1
    return X

X64 = sample_input_law(64, 256, seed=31415926)
for b in range(4):
    np.save(f"/work/test16_{b}.npy", X64[16*b:16*(b+1)])
waits = [int(np.argmax(X64[i, :, 7] != 0)) if np.any(X64[i, :, 7] != 0) else 256 for i in range(64)]
print(f"\nSaved /work/test16_0..3.npy (64 held-out seqs). First ch7!=0 pulse wait: median={np.median(waits):.0f}, p90={np.percentile(waits,90):.0f}, max={max(waits)}")
