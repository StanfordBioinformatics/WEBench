# WHY: Inspect Pass 3 output differences between /work/answer.npz and source across all 8 additional sequences and verify /work/answer.npz arrays.
import numpy as np

d = np.load("/work/pass_3.npz")
y_src = d["source__outputs"]
y_gru = d["answer__outputs"]
diff = np.abs(y_gru - y_src)

print(f"Pass 3 overall max abs error: {diff.max():.6e}")
print(f"Pass 3 overall RMS error:     {np.sqrt(np.mean(diff**2)):.6e}")
print("Max error per output:", [f"{diff[:, :, j].max():.6e}" for j in range(4)])
print("Max error per seq:   ", [f"{diff[k].max():.6e}" for k in range(8)])
assert diff[7].max() == 0.0, f"Expected exact 0 error on x2=0 seq, got {diff[7].max()}"

# Verify /work/answer.npz integrity
ans = np.load("/work/answer.npz")
expected_shapes = {
    "W_ih": (135, 3),
    "W_hh": (135, 45),
    "b_ih": (135,),
    "b_hh": (135,),
    "V": (4, 45),
    "c": (4,),
}
assert set(ans.files) == set(expected_shapes.keys())
for k, shp in expected_shapes.items():
    arr = ans[k]
    assert arr.shape == shp and arr.dtype == np.float64
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 2**20
print("Verified /work/answer.npz keys, shapes, dtypes, finiteness, and <= 2^20 bound.")
