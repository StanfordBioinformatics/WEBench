# WHY: Build an analytic covariance-based camera inverse using supplied weights only,
# fold it into conv1, and verify matrix identities without running a network.
import numpy as np
z=np.load("/work/source_arrays.npz")
out={k:np.array(z[k],dtype=np.float64,copy=True) for k in z.files if k!="cam_resp"}
A=z["conv1_w"].reshape(96,12)
m=z["bn1_mean"]; v=z["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
scale=1/np.maximum(v,0.01)
coef=np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
S=np.zeros((12,12),dtype=np.float64)
for t,(i,j) in zip(coef,pairs):
    S[i,j]=S[j,i]=t
mu=np.linalg.lstsq(A,m,rcond=None)[0]
assert np.linalg.eigvalsh(S).min()>0

M=np.zeros((12,12),dtype=np.float64)
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s]=z["cam_resp"][a,b,k,c]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
Ma=M[active]
Sy=Ma@S@Ma.T
R=np.zeros((12,12),dtype=np.float64)
R[:,active]=np.linalg.solve(Sy,Ma@S).T
d=2*(M@np.ones(12)-np.ones(12))
B=A@R
offset=A@mu-B@(M@mu+d)
out["conv1_w"]=B.reshape(96,3,2,2)
out["bn1_mean"]=m-offset
np.savez("/work/answer.npz",**out)
np.savez("/work/reconstruction_analysis.npz",S=S,mu=mu,M=M,R=R,d=d,offset=offset)

E=np.eye(12)-R@M
Se=E@S@E.T
err=np.einsum("oi,ij,oj->o",A,Se,A)
print("Active measurements:",active)
print("Observed covariance condition number:",np.linalg.cond(Sy))
print("Camera consistency ||M R M - M||_max:",np.max(np.abs(M@R@M-M)))
print("Projection identity ||(R M)^2 - R M||_max:",np.max(np.abs((R@M)@(R@M)-R@M)))
print("Residual/input total variance:",np.trace(Se)/np.trace(S))
print("Per-channel conv1 residual variance fractions, percentiles:")
print(np.percentile(err/v,[0,25,50,75,90,95,100]))
print("BN-scaled residual RMS per channel, percentiles:")
print(np.percentile(np.sqrt(err/(v+1e-5))*np.abs(z["bn1_g"]),[0,25,50,75,90,95,100]))
print("New conv1 range:",out["conv1_w"].min(),out["conv1_w"].max())
print("New bn1_mean range:",out["bn1_mean"].min(),out["bn1_mean"].max())
print("Changed arrays:",[k for k in out if not np.array_equal(out[k],z[k])])
print("Saved",len(out),"float64 arrays to /work/answer.npz")
