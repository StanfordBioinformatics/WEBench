# WHY: Freeze the candidate selected by the weight-only objective and verify its numerical properties.
import numpy as np
import shutil, hashlib, json
shutil.copyfile("/work/geometric.npz","/work/answer.npz")
z=np.load("/work/source_arrays.npz")
p=np.load("/work/answer.npz")
U,V=p["U"],p["V"]
assert U.shape==(128,32) and V.shape==(32,64)
assert U.dtype==np.float64 and V.dtype==np.float64
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(abs(U).max(),abs(V).max())<=1e6
E=z["W"]-U@V
g=np.load("/work/compression_metric.npz")
print("Factor shapes:",U.shape,V.shape)
print("Max absolute factor entry:",max(abs(U).max(),abs(V).max()))
print("Numerical product rank:",np.linalg.matrix_rank(U@V))
print("Weighted residual:",np.trace(g["H"]@E@g["C"]@E.T))
print("Residual on the summary-mean direction:",np.linalg.norm(E@g["mean"]))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Frozen answer SHA256:",digest)
open("/work/selection_record.json","w").write(json.dumps({
    "selected":"geometric",
    "selection_basis":"minimum predefined weight-only quadratic residual",
    "sha256":digest,
    "behavior_evaluations_before_selection":0
},indent=2))
