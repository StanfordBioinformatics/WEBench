# WHY: Derive a covariance-based mosaic decoder and measure its weight-space reconstruction uncertainty.
import numpy as np
S=np.load("/work/moment_system.npz")
K=S["K"]; C=S["fullcov"]; var=S["var"]
mu=np.linalg.lstsq(K,S["mean"],rcond=None)[0]
R=np.asarray(W["cam_resp"])
# Standardised camera cell u = H x + d, in C,H,W order.
H=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                H[4*k+s,4*c+s]=R[a,b,k,c]
d=2*(H@np.ones(12)-1)
active=np.flatnonzero(np.linalg.norm(H,axis=1)>0)
J=H[active]
V=J@C@J.T
A=C@J.T@np.linalg.inv(V)
E=C-A@J@C
retained=np.einsum("oi,ij,oj->o",K,C-E,K)/var
std=np.asarray(W["bn1_g"])*np.sqrt(var/(var+1e-5))
print("camera cell covariance eigenvalues:",np.linalg.eigvalsh(V))
print("reconstruction covariance trace ratio:",np.trace(C-E)/np.trace(C))
print("first-layer retained variance quantiles:",
      np.quantile(retained,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("mean retained variance:",retained.mean())
print("decoder A (RGB sites x 4 camera values):\n",np.round(A,4))
print("residual covariance eigenvalues:",np.linalg.eigvalsh(E))
print("BN1 bias quantiles:",np.quantile(W["bn1_b"],[0,.1,.25,.5,.75,.9,1]))
print("lowest-retention channels: index,retention,bias,gamma")
for i in np.argsort(retained)[:20]:
    print(i,round(retained[i],4),float(W["bn1_b"][i]),float(W["bn1_g"][i]))
np.savez("/work/decoder.npz",C=C,mu=mu,H=H,d=d,J=J,A=A,E=E,retained=retained,active=active)
# Fold x_hat = mu + A (u_active - J mu - d_active) into conv1 and BN1.
out={k:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k!="cam_resp"}
Knew=np.zeros_like(K)
Knew[:,active]=K@A
offset=K@(mu-A@(J@mu+d[active]))
out["conv1_w"]=Knew.reshape(96,3,2,2)
out["bn1_mean"]=np.asarray(W["bn1_mean"])-offset
np.savez("/work/cell_lmmse.npz",**out)
np.savez("/work/answer.npz",**out)
print("Saved baseline /work/cell_lmmse.npz and /work/answer.npz")
