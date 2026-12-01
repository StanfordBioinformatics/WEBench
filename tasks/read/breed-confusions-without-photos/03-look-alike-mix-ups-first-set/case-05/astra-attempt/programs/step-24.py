# WHY: Copy the selected, previously defined score matrix into the submission file and verify unchanged weights.
import numpy as np, shutil
shutil.copyfile("/work/candidates/map_0101.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
assert a.files==["S"]
assert a["S"].shape==(8,8) and a["S"].dtype==np.float64
assert np.isfinite(a["S"]).all()
z=np.load("/work/source_weights.npz")
assert all(np.array_equal(np.asarray(W[k]),z[k]) for k in W)
print("Predicted map:",a["S"].argmax(axis=1).tolist())
print("All supplied weights remain identical.")
