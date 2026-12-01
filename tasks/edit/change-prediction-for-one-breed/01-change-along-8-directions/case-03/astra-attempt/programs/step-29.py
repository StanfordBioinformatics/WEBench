# WHY: Construct a single analytic, rank-at-most-eight gated concept edit from summary statistics and weights.
import numpy as np
from scipy.optimize import linprog

w=np.load("/work/weights.npz")
s=np.load("/work/summaries.npz")
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]
mu=s["mu"]; center=s["bgmean"]; C=s["C"]
p=128

# Fixed isotropic covariance regularization and geometric whitening.
ridge=np.trace(C)/p
evals,Q=np.linalg.eigh(C+ridge*np.eye(p))
whitener=(Q*(1/np.sqrt(evals)))@Q.T
u=whitener@(mu-center)
distance=np.linalg.norm(u)
u=u/distance
d=whitener@u

# A fixed 2-sigma gate in L1-normalized feature geometry.
# For Y=128*g/sum(g), v@g = sum(g)/128 * (d@(Y-center)-2).
threshold=2.0
v=d-((d@center+threshold)/p)*np.ones(p)

# Weight-only output synthesis. All these rows had zero measured activation;
# no behavior score is used in the optimization.
rows=np.array([100,76,85,103,122,66,10,32])
P=np.eye(4)-np.ones((4,4))/4
desired=np.array([0.,1.,-1.,0.])
outbasis=P@B[:,rows]
sol=linprog(np.ones(len(rows)),A_eq=outbasis,b_eq=desired,
            bounds=[(0,None)]*len(rows),method="highs")
if not sol.success:
    raise RuntimeError(sol.message)
coef=sol.x
assert np.max(np.abs(outbasis@coef-desired))<1e-8

# A fixed Lipschitz-scale gain, computed from weights and covariance only.
gain=0.5*np.linalg.norm(B[1]-B[2])*np.linalg.norm(A,2)*np.sqrt(np.trace(C))
U=np.zeros((128,8),dtype=np.float64)
V=np.zeros((8,129),dtype=np.float64)
used=0
for j,c in zip(rows,coef):
    if c<=1e-10:
        continue
    U[j,used]=1.
    V[used,:128]=gain*c*v-A[j]
    V[used,128]=-b[j]
    used+=1
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",rows=rows,coef=coef,v=v,d=d,
         threshold=threshold,gain=gain,ridge=ridge,distance=distance)
print("Covariance ridge:",ridge)
print("Whitened target-mean distance:",distance)
print("Fixed gate radius:",threshold)
print("Weight-derived gain:",gain)
print("Output synthesis coefficients:",list(zip(rows.tolist(),coef.tolist())))
print("Centered output direction:",outbasis@coef)
print("Rows changed / rank bound:",used)
print("Maximum submitted magnitude:",max(np.max(np.abs(U)),np.max(np.abs(V))))
print("Finite:",np.isfinite(U).all() and np.isfinite(V).all())
