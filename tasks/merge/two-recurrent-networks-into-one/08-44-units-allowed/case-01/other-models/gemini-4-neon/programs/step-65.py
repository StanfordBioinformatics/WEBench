# WHY: Copy cand_final1.npz to /work/answer.npz and verify exact submission schema (keys, shapes, float64 dtype, finiteness, entry magnitude <= 1e8, and L12 spectral radius).
import shutil
import numpy as np

shutil.copyfile("/work/cand_final1.npz", "/work/answer.npz")
ans = np.load("/work/answer.npz")
expected = {
    "W_ih": (132, 8),
    "W_hh": (132, 44),
    "b_ih": (132,),
    "b_hh": (132,),
    "V":    (8, 44),
    "c":    (8,),
}
assert set(ans.files) == set(expected.keys()), f"Key mismatch: {ans.files}"
total_params = 0
max_mag = 0.0
for k, shp in expected.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} has non-finite entries!"
    m = float(np.abs(arr).max())
    assert m <= 1e8, f"{k} max magnitude {m} > 1e8"
    max_mag = max(max_mag, m)
    total_params += arr.size
    print(f"  {k:5s}: shape={str(arr.shape):10s} dtype={arr.dtype} min={arr.min():+10.4f} max={arr.max():+10.4f} fro={np.linalg.norm(arr):10.4f}")

Aw = ans["W_hh"][88:132][:12, :12]
eigs = np.linalg.eigvals(Aw)
print(f"Total parameters: {total_params} (expected 7488), max magnitude: {max_mag:.2f} (limit 1e8)")
print(f"L12 max |eig|: {np.abs(eigs).max():.6f}, eigs={np.round(eigs[np.argsort(-np.abs(eigs))], 4)}")
