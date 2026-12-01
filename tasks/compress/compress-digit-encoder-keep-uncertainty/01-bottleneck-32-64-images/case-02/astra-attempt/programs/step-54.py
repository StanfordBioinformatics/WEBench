# WHY: Copy the selected, previously constructed candidate unchanged into the required submission file and verify its tensor constraints.
import numpy as np, shutil, json, hashlib
selected="/work/coupled_20.npz"
destination="/work/answer.npz"
shutil.copyfile(selected,destination)
with np.load(destination) as f:
    assert set(f.files)=={"U","V"}
    U=f["U"]; V=f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert np.max(np.abs(U))<=1e6 and np.max(np.abs(V))<=1e6
    print("Shapes:",U.shape,V.shape)
    print("Dtypes:",U.dtype,V.dtype)
    print("Maximum magnitudes:",np.max(np.abs(U)),np.max(np.abs(V)))
    print("Numerical product rank:",np.linalg.matrix_rank(U@V))
assert open(selected,"rb").read()==open(destination,"rb").read()
metrics=json.load(open("/work/full_metrics.json"))
print("Selected measurements:",next(r for r in metrics if r["name"]=="coupled_20"))
print("SHA256:",hashlib.sha256(open(destination,"rb").read()).hexdigest())
