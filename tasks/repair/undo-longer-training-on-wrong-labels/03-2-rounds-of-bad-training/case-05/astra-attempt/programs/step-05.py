# WHY: Examine weight-only consistency of the proposed drift reversal, including possible output-row mixing.
import numpy as np
W=np.load("/work/weights.npz"); A=W["fc1_w"]; B=W["fc2_w"]; b=W["fc1_b"]
F=np.load("/work/drift_models.npz")
u=.5*(F["tanh"]+F["rms"]); m0=A.mean(1)-u
Ac=A-A.mean(1,keepdims=True)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("estimated u mean/sd/range",u.mean(),u.std(),u.min(),u.max())
print("corrected A rowmean mean/sd",m0.mean(),m0.std())
print("B correlations with estimated original rowmeans",np.corrcoef(np.r_[m0[None,:],B])[0,1:])
print("B common correlations [u,m0,Ac norm]",np.corrcoef(np.stack([B.mean(0),u,m0,np.linalg.norm(Ac,axis=1)]))[0,1:])
for label,idx in [("unaffected",[0,1,5,6]),("lost dog",[4,7,8]),("lost cat",[2,3,9]),("recipients",[10,11])]:
    z=B[idx]
    print(label,"mean/std/skew",z.mean(),np.mean(z.std(1)),np.mean(np.mean((z-z.mean(1,keepdims=True))**3,axis=1)/z.std(1)**3))
# Unit bins are defined by incoming weights, not by activations.
for name,z in [("incoming centered norm",np.linalg.norm(Ac,axis=1)),("original mean estimate",m0),("drift",u)]:
    print("bins by",name)
    for inds in np.array_split(np.argsort(z),4):
        print(" range",z[inds].min(),z[inds].max(),"group means",
              [B[np.ix_(idx,inds)].mean() for idx in [[0,1,5,6],[4,7,8],[2,3,9],[10,11]]])
C=B-B.mean(0)
for target,lost in [(10,[4,7,8]),(11,[2,3,9])]:
    print("recipient",target,"weight geometric unmixing")
    v=C[lost].sum(0)
    print("projection onto lost-group sum",np.dot(C[target],v)/np.dot(v,v))
    for k in [0,.1,.2,.3]:
        z=C[target]-k*v
        print(k,"std",z.std(),"cov own group",np.corrcoef(z,v)[0,1],"quantiles",np.quantile(z,[.1,.5,.9]))
# Cross-layer projections retain strong individual-class directions after rank-one repair.
Ar=A-u[:,None]
print("B centered Ar norms",np.linalg.norm(C@Ar,axis=1))
print("Ar singular values",np.linalg.svd(Ar,compute_uv=False)[:12])
