# WHY: Compare cand_h2_v1, cand_h2_modal2, and cand_h2_modal3 on val16 from Passes 1-5 and generate 4 fresh 16-sequence batches from the public input law for large-sample verification.
import numpy as np

p1 = np.load('/work/pass_1.npz')
p2 = np.load('/work/pass_2.npz')
yA, yB = p1['A__outputs'], p2['B__outputs']

def score(y_true, y_hat):
    ybar = y_true.mean(axis=(0, 1), keepdims=True)
    num_i = np.sum((y_hat - y_true)**2, axis=(1, 2))
    den_i = np.sum((y_true - ybar)**2, axis=(1, 2))
    n = len(num_i)
    r = num_i.mean() / den_i.mean()
    z = (num_i - r * den_i) / den_i.mean()
    se_r = np.sqrt(np.var(z, ddof=1) / n)
    hi16 = np.sqrt(max(r + 1.959964 * se_r, 0))
    return np.sqrt(r), hi16, float(np.sqrt(np.max(num_i / den_i)))

print("Candidate       |   E_A (95%HI)    |   E_B (95%HI)    |   F_A (95%HI)    |   F_B (95%HI)    | max(all 4)")
for cname, pfile, key in [
    ('cand_h2_v1',     '/work/pass_3.npz', 'cand_h2_v1__outputs'),
    ('cand_h2_modal2', '/work/pass_4.npz', 'cand_h2_modal2__outputs'),
    ('cand_h2_modal3', '/work/pass_5.npz', 'cand_h2_modal3__outputs'),
]:
    yC = np.load(pfile)[key]
    ea = score(yA, yC[:,:,:4])
    eb = score(yB, yC[:,:,4:])
    fa = score(yA[:,192:], yC[:,192:,:4])
    fb = score(yB[:,192:], yC[:,192:,4:])
    mx = max(ea[1], eb[1], fa[1], fb[1])
    print(f"{cname:15s} | {ea[0]:.5f} ({ea[1]:.5f}) | {eb[0]:.5f} ({eb[1]:.5f}) | {fa[0]:.5f} ({fa[1]:.5f}) | {fb[0]:.5f} ({fb[1]:.5f}) | {mx:.5f}")

# Generate 4 independent fresh 16-sequence batches (64 sequences total) from the public input law!
def sample_input_law(n, T=256, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, T, 8), dtype=np.float64)
    vals_129 = np.arange(-64, 65) / 64.0
    a_pulse_vals = np.concatenate([np.arange(32, 65), -np.arange(32, 65)]) / 64.0
    for i in range(n):
        for ch in [0, 1, 2]:
            t = 0
            while t < T:
                seg_len = int(rng.integers(8, 49))
                val = vals_129[int(rng.integers(0, 129))]
                X[i, t:min(T, t + seg_len), ch] = val
                t += seg_len
        for ch in [3, 4, 5]:
            m = int(rng.integers(16, 65))
            ks = rng.integers(-m, m + 1, size=T)
            X[i, :, ch] = ks / 64.0
        t = 0
        while t < T:
            if rng.random() < (1.0 / 24.0):
                plen = int(rng.integers(1, 4))
                a = a_pulse_vals[int(rng.integers(0, len(a_pulse_vals)))]
                u = rng.random()
                b = a if u < 0.5 else (-a if u < 0.75 else 0.0)
                end = min(T, t + plen)
                X[i, t:end, 6] = a
                X[i, t:end, 7] = b
                t = end
            else:
                t += 1
    return X

for b in range(1, 5):
    Xb = sample_input_law(16, 256, seed=1000 + b)
    np.save(f'/work/test_b{b}.npy', Xb)
print("\nSaved /work/test_b1.npy .. /work/test_b4.npy (64 fresh sequences total).")
