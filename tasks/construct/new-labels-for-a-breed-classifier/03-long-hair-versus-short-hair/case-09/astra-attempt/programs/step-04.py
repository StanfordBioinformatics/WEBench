# WHY: Measure relationships between incoming and outgoing weights, plus scale-adjusted weight Gram matrices; no activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
z=np.load("/work/weight_geometry.npz")
A,b,F,c,long,short=(z[k] for k in ["A","b","F","c","long","short"])
Ac=A-A.mean(0)
y=np.full(20,-1.); y[long]=1.
on=np.linalg.norm(Ac,axis=0)
fn=np.linalg.norm(F,axis=1)
rs=F.sum(1)
raw=Ac.T@y
features=np.array([fn,rs,c,on,A.mean(0),raw])
print("Correlations: fc1 row norm, row sum, bias, centered outgoing norm, outgoing mean, group contrast")
print(np.corrcoef(features))
print("Lowest and highest fc1 row-sum units:")
for j in np.r_[np.argsort(rs)[:12],np.argsort(rs)[-12:]]:
    print(j,"row_sum",round(rs[j],4),"row_norm",round(fn[j],4),"bias",round(c[j],4),"out_norm",round(on[j],4),"group",round(raw[j],4))
print("Scale-adjusted versus unadjusted output row Gram:")
K=Ac@Ac.T
D=fn**2/np.mean(fn**2)
Kd=(Ac*D)@Ac.T
print("Relative Frobenius difference",np.linalg.norm(Kd-K)/np.linalg.norm(K))
print("Unadjusted Gram eigenvalues:",np.linalg.eigvalsh(K))
print("fc1 covariance-weighted Gram eigenvalues:",np.linalg.eigvalsh(Ac@F@F.T@Ac.T))
# An incoming-weight angular kernel measures row similarity after rectification
# without evaluating the network on any specific input.
R=(F@F.T)/np.outer(fn,fn)
R=np.clip(R,-1,1)
theta=np.arccos(R)
Kr=np.outer(fn,fn)*(np.sin(theta)+(np.pi-theta)*R-1)/(2*np.pi)
Kh=Ac@Kr@Ac.T
print("Centered angular-kernel Gram eigenvalues:",np.linalg.eigvalsh(Kh))
np.savez("/work/weight_kernels.npz", K=K, Kd=Kd, Kh=Kh)
