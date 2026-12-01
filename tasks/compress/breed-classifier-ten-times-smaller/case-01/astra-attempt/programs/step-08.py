# WHY: Fit a PSD coefficient-space metric using weight quadratic forms and
# bias-derived directions only. No inputs, outputs, or activations are generated.
import numpy as np
from scipy.optimize import nnls
z=np.load("/work/source_weights.npz")
m=np.load("/work/channel_directions.npz")["m1"]
w=z["conv1_w"].reshape(32,3,15)
ys,xs=np.mgrid[-1:2,-2:3]
xy=np.stack([ys.ravel(),xs.ravel()],axis=1)
r2=((xy[:,None]-xy[None,:])**2).sum(2)
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
colors/=np.linalg.norm(colors,axis=1)[:,None]
lengths=[0.,.5,1.,2.,4.,8.,16.]
basis=[]
labels=[]
for c in range(3):
    for length in lengths:
        Q=np.eye(15) if length==0 else np.exp(-r2/(2*length*length))
        C=np.outer(colors[c],colors[c])
        G=np.kron(C,Q)
        basis.append(G)
        labels.append((c,length))
basis=np.array(basis)
flat=w.reshape(32,-1)
A=np.einsum("oi,kij,oj->ok",flat,basis,flat,optimize=True)
# Match relative quadratic norms, with a fixed ridge against unstable mixtures.
target=m*m
scale=A.mean(0)
An=A/scale[None,:]/target[:,None]
reg=.08
coef=nnls(np.vstack([An,np.sqrt(reg)*np.eye(An.shape[1])]),
          np.r_[np.ones(32),np.zeros(An.shape[1])])[0]/scale
pred=A@coef
print("Relative quadratic-norm RMS error:",float(np.sqrt(np.mean((pred/target-1)**2))))
for label,a in zip(labels,coef):
    if a>1e-5:print("basis",label,"coefficient",round(float(a),6))
G=np.einsum("k,kij->ij",coef,basis)
s=np.linalg.eigvalsh(G)
print("PSD metric eigenvalue range:",s[0],s[-1])
print("Quadratic norm ratio quantiles:",np.quantile(pred/target,[0,.25,.5,.75,1]))
np.savez("/work/stem_metric.npz",colors=colors,lengths=lengths,coefficients=coef,G=G)
