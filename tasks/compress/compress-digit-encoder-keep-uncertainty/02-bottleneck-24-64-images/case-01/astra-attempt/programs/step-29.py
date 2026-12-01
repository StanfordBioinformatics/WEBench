# WHY: Select by the stated analytic coherent weight metric, not by optimizing
# EXECUTE errors; copy the already-built factors unchanged into the submission.
import numpy as np, json, shutil
Z=np.load("/work/source_arrays.npz")
S=np.load("/work/input_statistics.npz")
names=json.load(open("/work/designs.json"))["names"]
A=Z["W"]; m=S["mean"]; C0=S["cov"]
C=np.outer(m,m)+.85*C0+.15*np.diag(np.diag(C0))
C+=1e-4*np.trace(C0)/64*np.eye(64)
T=np.vstack([Z["M"],Z["L"]])
G=T.T@T
H=G+np.diag(np.diag(G))
objectives={}
for name in names:
    F=np.load(f"/work/{name}.npz")
    E=A-F["U"]@F["V"]
    objectives[name]=float(np.trace(H@E@C@E.T))
    print(name, "common coherent weight objective",objectives[name],
          "empirical objective",float(np.trace(H@E@S["second"]@E.T)))
selected=min(objectives,key=objectives.get)
assert selected=="coherent"
shutil.copyfile(f"/work/{selected}.npz","/work/answer.npz")
F=np.load("/work/answer.npz")
B=F["U"]@F["V"]
print("Saved unchanged:",selected)
print("Shapes and dtypes:",[(k,F[k].shape,str(F[k].dtype)) for k in F.files])
print("Finite:",all(np.isfinite(F[k]).all() for k in F.files))
print("Max factor magnitude:",max(float(np.max(np.abs(F[k]))) for k in F.files))
print("Numerical rank:",np.linalg.matrix_rank(B))
print("Relative weight residual:",np.linalg.norm(A-B)/np.linalg.norm(A))
print("Mean-map preservation error:",np.linalg.norm((A-B)@m))
