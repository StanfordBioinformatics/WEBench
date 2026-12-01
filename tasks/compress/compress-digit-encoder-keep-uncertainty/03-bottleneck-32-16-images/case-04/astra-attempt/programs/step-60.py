# WHY: Select an already-evaluated, prebuilt candidate and save the required submission unchanged.
import numpy as np, shutil, json, hashlib
shutil.copyfile("/work/candidates/h50_a4.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
assert set(F.files)=={"U","V"}
assert F["U"].shape==(128,32) and F["V"].shape==(32,64)
for k in F.files:
    assert F[k].dtype==np.float64
    assert np.isfinite(F[k]).all()
    assert np.max(np.abs(F[k]))<=1e6
print("Selected h50_a4: rank-32 two-sided weighted SVD.")
print("H = G + 4 diag(diag(G)), G = M.T M + 0.5 L.T L.")
print("S = mean mean.T + 0.5 covariance + 0.5 diagonal variance prior.")
print("Shapes:",F["U"].shape,F["V"].shape)
print("Max absolute factor entries:",np.max(np.abs(F["U"])),np.max(np.abs(F["V"])))
print("Product rank:",np.linalg.matrix_rank(F["U"]@F["V"]))
for file in ["/work/calibration_comparison.json","/work/robustness_comparison.json",
             "/work/affine_comparison.json"]:
    for r in json.load(open(file)):
        if r["name"]=="h50_a4": print(r)
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
