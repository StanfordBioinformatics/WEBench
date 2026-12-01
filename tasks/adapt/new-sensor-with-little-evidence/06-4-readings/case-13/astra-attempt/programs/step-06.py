# WHY: Derive an uncertainty-aware affine sensor correction from posterior moments, then copy the source classifier.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
D = np.load("/work/calibration_posterior.npz")
mu, C, P = S["mu"], E["C"], S["P"]
planes = E["planes"].astype(int)
theta, lg, beta, w = D["theta"], D["loggain"], D["beta"], D["weight"]
N = len(w)

EA = np.zeros((12,12))
EACAt = np.zeros((12,12))
Em = np.zeros(12)
Emmt = np.zeros((12,12))
EB = np.zeros((12,12))
EBbeta = np.zeros(12)

for start in range(0,N,4096):
    stop = min(start+4096,N)
    sl = slice(start,stop)
    A = np.zeros((stop-start,12,12))
    B = np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        co, si = np.cos(theta[sl,b]), np.sin(theta[sl,b])
        g = np.exp(lg[sl,b])
        A[:,i,i] = g*co
        A[:,i,j] = -g*si
        A[:,j,i] = g*si
        A[:,j,j] = g*co
        B[:,i,i] = co/g
        B[:,i,j] = si/g
        B[:,j,i] = -si/g
        B[:,j,j] = co/g
    mt = A@mu + beta[sl]
    EA += np.einsum("n,nij->ij",w[sl],A)
    EACAt += np.einsum("n,nij->ij",w[sl],(A@C)@A.transpose(0,2,1))
    Em += np.einsum("n,ni->i",w[sl],mt)
    Emmt += np.einsum("n,ni,nj->ij",w[sl],mt,mt)
    EB += np.einsum("n,nij->ij",w[sl],B)
    EBbeta += np.einsum("n,nij,nj->i",w[sl],B,beta[sl])

mean_uncertainty = Emmt - np.outer(Em,Em)
Ctarget = EACAt + mean_uncertainty
Ctarget = (Ctarget+Ctarget.T)/2
cross = C@EA.T
K = np.linalg.solve(Ctarget,cross.T).T
residual = C - K@cross.T
residual = (residual+residual.T)/2
Rz = P@residual@P.T

answer = {k: np.array(S[k],dtype=np.float64) for k in S.files}
answer["mu"] = np.asarray(Em,dtype=np.float64)
answer["P"] = np.asarray(P@K,dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.savez("/work/predictive_moments.npz",EA=EA,EACAt=EACAt,mean=Em,
         Ctarget=Ctarget,mean_uncertainty=mean_uncertainty,K=K,
         residual=residual,Rz=Rz,EB=EB,EBbeta=EBbeta)

np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("submitted target centering",Em)
print("calibration-mean uncertainty diagonal",np.diag(mean_uncertainty))
print("source-whitened reconstruction residual eigenvalues",np.linalg.eigvalsh(Rz))
print("source-whitened residual trace",np.trace(Rz))
V = S["W1"]
print("first-layer variance residual fraction",
      np.trace(V@Rz@V.T)/np.sum(V*V))
T = S["W3"]@S["W2"]@S["W1"]
T -= T.mean(axis=0)
print("linear-path variance residual fraction",
      np.trace(T@Rz@T.T)/np.sum(T*T))
print("new P singular values",np.linalg.svd(answer["P"],compute_uv=False))
print("all entries finite",all(np.isfinite(v).all() for v in answer.values()))
print("maximum entry magnitude",max(np.abs(v).max() for v in answer.values()))
