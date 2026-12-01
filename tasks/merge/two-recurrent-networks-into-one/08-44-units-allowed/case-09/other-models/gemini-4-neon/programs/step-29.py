# WHY: Copy the winning weight-engineered candidate /work/cand_v3c.npz to /work/answer.npz, verify exact submission schema and bounds, and generate 5 fresh iid sequences for final verification of /work/answer.npz.
import shutil
import numpy as np

shutil.copyfile('/work/cand_v3c.npz', '/work/answer.npz')

ans = np.load('/work/answer.npz')
expected = {
    'W_ih': (132, 8),
    'W_hh': (132, 44),
    'b_ih': (132,),
    'b_hh': (132,),
    'V':    (8, 44),
    'c':    (8,),
}
assert set(ans.files) == set(expected.keys()), f"Key mismatch: {ans.files}"
for k, shp in expected.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} has non-finite entries"
    assert np.max(np.abs(arr)) <= 1e8, f"{k} exceeds 1e8"
    print(f"  {k:4s}: shape={arr.shape}, dtype={arr.dtype}, norm={np.linalg.norm(arr):.4e}, maxabs={np.max(np.abs(arr)):.4e}")

# Count parameters
n_params = sum(ans[k].size for k in expected)
print(f"Total parameters: {n_params} (expected 7488)")
assert n_params == 7488

# Generate 5 brand-new sequences for final check on /work/answer.npz
rng = np.random.default_rng(314159)
X5 = np.zeros((5, 256, 8), dtype=np.float64)
vals_012 = np.arange(-64, 65, dtype=np.float64) / 64.0
a_vals_345 = np.arange(16, 65, dtype=np.int64)
a_vals_67 = np.concatenate([np.arange(-64, -31), np.arange(32, 65)]).astype(np.float64) / 64.0
for i in range(5):
    for c in range(3):
        t = 0
        while t < 256:
            seg_len = int(rng.integers(8, 49))
            X5[i, t:min(256, t + seg_len), c] = vals_012[rng.integers(0, len(vals_012))]
            t += seg_len
    for c in range(3, 6):
        k = int(a_vals_345[rng.integers(0, len(a_vals_345))])
        X5[i, :, c] = rng.integers(-k, k + 1, size=256) / 64.0
    t = 0
    while t < 256:
        if rng.random() < (1.0 / 24.0):
            dur = int(rng.integers(1, 4))
            a = a_vals_67[rng.integers(0, len(a_vals_67))]
            u = rng.random()
            v7 = a if u < 0.5 else (-a if u < 0.75 else 0.0)
            end = min(256, t + dur)
            X5[i, t:end, 6] = a
            X5[i, t:end, 7] = v7
            t = end
        else:
            t += 1
np.save('/work/final_x5.npy', X5)
print("Verified /work/answer.npz schema and saved /work/final_x5.npy.")
