# WHY: Compare two specified weight-only designs and their alignment with fixed fc1 weights.
import numpy as np
D = np.load("/work/head_weights.npz")
A,b,F,fb = (D[k] for k in ("A","b","F","fb"))
np.set_printoptions(precision=5, suppress=True, linewidth=180)
c = np.r_[np.full(6,1/6),np.full(14,-1/14)]
P = np.eye(20)
P[:6,:6] -= 1/6
P[6:,6:] -= 1/14
B = P@A
v = c@A
G = F@F.T
s = np.linalg.svd(B,compute_uv=False)[:18]
lam = np.median(s*s)
cr = c - P@np.linalg.solve(B@B.T + lam*np.eye(20), B@v)
vr = cr@A
scale = (v@v)/(vr@v)
cr *= scale
vr = cr@A
print("Within-species spectral median (ridge):",lam)
print("Ordinary averaging coefficients:", c)
print("Regularized coefficients:", cr)
print("Regularized contrast scale:",scale)
for name,q in [("mean",c),("regularized",cr)]:
    w=q@A
    print(name, "norm",np.linalg.norm(w), "coordinate sum",w.sum(),
          "inherited bias",q@b, "fc1-weight metric",w@G@w,
          "fc1-metric cosine with mean",w@G@v/np.sqrt((w@G@w)*(v@G@v)))
print("Mean contrast fractions in largest fc1 left singular spaces:")
U,S,Vt=np.linalg.svd(F)
for k in (1,2,3,4,6,8,10,16,32,64):
    print(k, np.sum((U[:,:k].T@v)**2)/(v@v))
print("Group sizes log-ratio:",np.log(6/14))
print("Within-species average squared row spread:",
      np.mean(np.sum(B[:6]**2,axis=1)),
      np.mean(np.sum(B[6:]**2,axis=1)))
print("Head common-mode norm:",np.linalg.norm(A.mean(axis=0)))
np.savez("/work/weight_geometry.npz", c=c, cr=cr, ridge=np.array(lam))
