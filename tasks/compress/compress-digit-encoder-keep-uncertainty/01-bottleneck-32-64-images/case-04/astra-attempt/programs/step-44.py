# WHY: Copy the selected, previously constructed candidate into the submission
# file and verify its weight-only structural constraints without running a network.
import numpy as np, shutil, json, hashlib
src="/work/cov15_joint.npz"
dst="/work/answer.npz"
shutil.copyfile(src,dst)
with np.load(dst) as f:
    assert set(f.files)=={"U","V"}
    U=f["U"]; V=f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("U:",U.shape,U.dtype,"V:",V.shape,V.dtype)
    print("Product numerical rank:",np.linalg.matrix_rank(U@V))
    print("Maximum absolute factor entry:",max(np.abs(U).max(),np.abs(V).max()))
print("SHA256:",hashlib.sha256(open(dst,"rb").read()).hexdigest())
json.dump({
    "candidate":"cov15_joint",
    "design":"Rank-32 two-sided weighted SVD; 15% diagonal covariance shrinkage",
    "source_calibration_passes":[1,10,11,12],
    "candidate_calibration_passes":[5,16,17,18],
    "stress_passes":list(range(22,38)),
    "unmeasured":"Hidden-test results and stochastic reconstruction gate"
},open("/work/submission_notes.json","w"),indent=2)
