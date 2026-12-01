# WHY: Build the candidate by an analytic, weights-only camera transformation.
# Recover patch moments from supplied tensors, then compose the conditional linear
# reconstruction with conv1. No examples or network evaluations are used.
import numpy as np
Z=np.load("/work/source_arrays.npz")
F=Z["conv1_w"].reshape(96,12)
v=Z["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
theta=np.linalg.lstsq(D/v[:,None],np.ones(96),rcond=None)[0]
Sigma=np.zeros((12,12))
for t,(i,j) in enumerate(pairs):
    Sigma[i,j]=Sigma[j,i]=theta[t]
mu=np.linalg.lstsq(F/np.sqrt(v[:,None]),Z["bn1_mean"]/np.sqrt(v),rcond=None)[0]
assert np.linalg.eigvalsh(Sigma).min()>0

A=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s]=Z["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(A,axis=1)>0)
Am=A[active]
R=np.zeros((12,12))
R[:,active]=np.linalg.solve(Am@Sigma@Am.T,Am@Sigma).T

# Standardised camera coordinates satisfy z = A*x + d.
d=2*(A@np.ones(12)-np.ones(12))
# Conditional reconstruction: x_hat = R*z + b.
b=mu-R@(A@mu+d)
out={k:np.array(Z[k],dtype=np.float64,copy=True) for k in Z.files if k!="cam_resp"}
out["conv1_w"]=(F@R).reshape(96,3,2,2)
out["bn1_mean"]=Z["bn1_mean"]-F@b

assert len(out)==35
for k,t in out.items():
    assert t.dtype==np.float64 and np.isfinite(t).all()
    assert np.max(np.abs(t))<=1e6
    if k.endswith("_var"):
        assert np.min(t)>=0
np.savez("/work/answer.npz",**out)
np.savez("/work/final_design.npz",A=A,R=R,b=b,mu=mu,Sigma=Sigma,d=d)

E=Sigma-R@A@Sigma
E=(E+E.T)/2
loss=np.einsum("oi,ij,oj->o",F,E,F)/v
print("Full mean tensor residual RMS:",np.sqrt(np.mean((F@mu-Z["bn1_mean"])**2)))
print("Full variance tensor relative residual RMS:",
      np.sqrt(np.mean((D@theta/v-1)**2)))
print("Inferred RGB means by channel/site:\n",((mu+2)/4).reshape(3,2,2))
print("Camera linear consistency:",np.max(np.abs(A@R@A-A)))
print("Camera affine consistency:",np.max(np.abs(A@b+A@R@d)))
print("Prior-predicted relative conv1 error quantiles:",
      np.quantile(loss,[0,.25,.5,.75,.9,1]))
print("Maximum new conv1 weight:",np.max(np.abs(out["conv1_w"])))
print("Maximum new BN1 mean:",np.max(np.abs(out["bn1_mean"])))
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],Z[k])])
print("Saved /work/answer.npz")
