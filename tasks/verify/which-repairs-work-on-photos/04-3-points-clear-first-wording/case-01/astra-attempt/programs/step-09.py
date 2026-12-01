# WHY: Check representation precision and residual structure in supplied weight matrices only.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D=H["D2_5"]
np.set_printoptions(precision=12,suppress=True,linewidth=180)
for name,X in [("source A",A),("source B",B),("D5/.55",D/.55),("D5/1.375",D/1.375),("B+D5/.55",B+D/.55),("B+D5/1.375",B+D/1.375)]:
    R=X.astype(np.float32).astype(float)
    U=np.abs(np.spacing(X.astype(np.float32)).astype(float))
    e=(X-R)/U
    print(name,"norm",np.linalg.norm(X),"round error",np.linalg.norm(X-R),
          "near-float32 fraction",np.mean(np.abs(e)<1e-5),
          "fraction near half-ULP",np.mean(np.abs(np.abs(e)-.5)<1e-5))
print("example source/edit entries")
print(np.column_stack([B.ravel()[:30],D.ravel()[:30],(D/1.375).ravel()[:30]]))
# See whether a shared class-common vector explains any quantization residual.
for scale in (.55,.8,1,1.375):
    X=B+D/scale
    R=X.astype(np.float32).astype(float)
    print(scale,"round residual sv",np.linalg.svd(X-R,compute_uv=False))
