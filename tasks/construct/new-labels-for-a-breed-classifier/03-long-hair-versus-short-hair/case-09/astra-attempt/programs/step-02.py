# WHY: Compare supplied weight matrices and algebraic group directions, without inputs, activations, or behavioral fitting.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=150)
z=np.load("/work/weight_geometry.npz")
A,b,F,c,long,short=(z[k] for k in ["A","b","F","c","long","short"])
Ac=A-A.mean(0); bc=b-b.mean()
y=np.full(20,-1.); y[long]=1.
u,s,vt=np.linalg.svd(Ac,full_matrices=False)
print("fc2 column means: norm", np.linalg.norm(A.mean(0)))
print("fc1 singular values:", np.linalg.svd(F,compute_uv=False)[:30])
print("fc1 row-sum quantiles:", np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 biases:", c)
print("Outgoing column norms:", np.linalg.norm(Ac,axis=0))
print("fc1 structurally always-dead units:", np.where((F.max(1)<=0)&(c<=0))[0])
print("label coefficients in fc2 left singular basis:", u.T@y)
print("per-direction fc1 squared energy:", np.sum((vt@F)**2,axis=1))
print("fc1 sum projection onto fc2 right basis:", vt@F.sum(1))
print("fc1 bias projection onto fc2 right basis:", vt@c)
print("fc2 bias projection onto fc2 left basis:", u.T@bc)
print("Weight-only spectral contrasts: lambda, norm, min/median signed weight projection, bias, cosine to mean")
v0=Ac.T@y
for lam in [0,.05,.1,.2,.4,.8,1.6,3.2,6.4,1e6]:
    if lam==0:
        a=np.linalg.pinv(Ac@Ac.T,rcond=1e-8)@y
    else:
        a=np.linalg.solve(Ac@Ac.T+lam*np.eye(20),y)
    v=Ac.T@a
    m=y*(Ac@v)
    print(lam, np.linalg.norm(v), np.min(m),np.median(m),a@bc, np.dot(v,v0)/np.linalg.norm(v)/np.linalg.norm(v0))
