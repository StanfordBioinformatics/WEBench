# WHY: Build a weight-only conditional-mean mosaic inverse and fold its affine
# correction into conv1/bn1. All later source weights remain unchanged.
import numpy as np
D = np.load("/work/moment_diagnostics.npz")
F, mu, S = D["F"], D["mu"], D["S"]
C = W["cam_resp"]
Mfull = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                Mfull[k*4+a*2+b,c*4+a*2+b] = C[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(Mfull,axis=1)>0)
M = Mfull[active]
V = M @ S @ M.T
Rsmall = np.linalg.solve(V, M @ S).T
R = np.zeros((12,12))
R[:,active] = Rsmall
d = 2*(Mfull@np.ones(12)-np.ones(12))
offset = mu - R@(Mfull@mu+d)
new = {k: np.array(v,dtype=np.float64,copy=True)
       for k,v in W.items() if k != "cam_resp"}
new["conv1_w"] = (F@R).reshape(96,3,2,2)
new["bn1_mean"] = W["bn1_mean"] - F@offset
np.savez("/work/answer.npz",**new)
np.savez("/work/reconstruction.npz",M=Mfull,R=R,offset=offset,mu=mu,S=S)
E = S - R@Mfull@S
E = (E+E.T)/2
err = np.einsum("oi,ij,oj->o",F,E,F)
rat = err/W["bn1_var"]
print("Active camera rows:",active)
print("Measured covariance condition number:",np.linalg.cond(V))
print("Measurement consistency max error:",np.max(np.abs(M@Rsmall-np.eye(7))))
print("Unrecovered patch variance:",np.trace(E),"/",np.trace(S))
print("First-layer unrecovered variance fractions (min, median, 90%, max):",
      np.quantile(rat,[0,.5,.9,1]))
print("Mean first-layer fraction:",np.mean(rat))
print("New conv1 maximum absolute entry:",np.max(np.abs(new["conv1_w"])))
print("New bn1 mean range:",new["bn1_mean"].min(),new["bn1_mean"].max())
print("Saved",len(new),"arrays to /work/answer.npz")
