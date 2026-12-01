# WHY: Construct an analytic affine sensor correction from posterior moments; retain all learned classifier layers.
import numpy as np
D=np.load("/work/source.npz")
C=np.load("/work/moments.npz")["C"]
samples=np.load("/work/sensor_posterior.npz")["samples"].reshape(-1,24)
pairs=D["planes"].astype(int); mu=D["mu"]; P=D["P"]
N=len(samples)
sumA=np.zeros((12,12))
sumT=np.zeros((12,12))
sumTbeta=np.zeros(12)
sumcenter=np.zeros(12)
sumcentercross=np.zeros((12,12))
sumcov=np.zeros((12,12))
for start in range(0,N,2048):
    p=samples[start:start+2048]; nb=len(p)
    A=np.zeros((nb,12,12)); T=np.zeros_like(A)
    for b,(i,j) in enumerate(pairs):
        c=np.cos(p[:,b]); s=np.sin(p[:,b]); g=np.exp(p[:,6+b])
        A[:,i,i]=A[:,j,j]=g*c
        A[:,i,j]=-g*s; A[:,j,i]=g*s
        T[:,i,i]=T[:,j,j]=c/g
        T[:,i,j]=s/g; T[:,j,i]=-s/g
    centers=A@mu+p[:,12:]
    sumA+=A.sum(axis=0); sumT+=T.sum(axis=0)
    sumTbeta+=np.einsum("nij,nj->i",T,p[:,12:])
    sumcenter+=centers.sum(axis=0)
    sumcentercross+=centers.T@centers
    sumcov+=(A@C@A.transpose(0,2,1)).sum(axis=0)
EA=sumA/N; ET=sumT/N; mean_sensor=sumcenter/N
mean_cov=sumcov/N
center_cov=sumcentercross/N-np.outer(mean_sensor,mean_sensor)
sensor_cov=mean_cov+center_cov
sensor_cov=(sensor_cov+sensor_cov.T)/2
# Cov(original reading, new reading) = C E[A]^T.
cross=C@EA.T
K=np.linalg.solve(sensor_cov,cross.T).T
Pnew=P@K
answer={k:np.array(D[k],dtype=np.float64) for k in
        ["mu","P","W1","b1","W2","b2","W3","b3"]}
answer["mu"]=np.asarray(mean_sensor,dtype=np.float64)
answer["P"]=np.asarray(Pnew,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/correction_moments.npz",EA=EA,ET=ET,mean_sensor=mean_sensor,
         mean_cov=mean_cov,center_cov=center_cov,sensor_cov=sensor_cov,K=K)

# Evaluate only analytic reconstruction covariance, never neural outputs/activations.
residual=C-cross@np.linalg.solve(sensor_cov,cross.T)
normalized_residual=P@residual@P.T
print("new normalization center:",mean_sensor)
print("posterior normalized reconstruction-error eigenvalues:",
      np.linalg.eigvalsh(normalized_residual))
print("mean normalized reconstruction MSE:",np.trace(normalized_residual)/12)

# Algebraic sanity check: a known, certain sensor transform must invert exactly.
pm=np.load("/work/moment_map.npz")["parameters"]
A0=np.zeros((12,12))
for b,ij in enumerate(pairs):
    c=np.cos(pm[b]); s=np.sin(pm[b]); g=np.exp(pm[6+b])
    A0[np.ix_(ij,ij)]=g*np.array([[c,-s],[s,c]])
K0=np.linalg.solve(A0@C@A0.T,A0@C).T
print("certain-transform inverse identity error:",np.max(np.abs(K0@A0-np.eye(12))))
print("unchanged learned layers:",
      all(np.array_equal(answer[k],D[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
for k,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
print("saved /work/answer.npz; maximum tensor magnitude:",
      max(np.max(np.abs(a)) for a in answer.values()))
