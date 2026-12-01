# WHY: Derive a linear minimum-mean-square sensor inverse from posterior moments and write the adapted network.
import numpy as np
q=np.load("/work/calibration_stats.npz")
s=np.load("/work/calibration_posterior.npz")
C,mu,planes=[q[k] for k in ["C","mu","planes"]]
planes=planes.astype(int)
theta,logg,beta,w=[s[k] for k in ["theta","logg","beta","w"]]
N=len(w)
EA=np.zeros((12,12)); Em=np.zeros(12)
Ecov=np.zeros((12,12)); Emm=np.zeros((12,12))
EL=np.zeros((12,12)); ELbeta=np.zeros(12)
for start in range(0,N,10000):
    end=min(start+10000,N); size=end-start
    A=np.zeros((size,12,12)); L=np.zeros_like(A)
    for b,(i,j) in enumerate(planes):
        t=theta[start:end,b]; l=logg[start:end,b]
        c=np.cos(t); ss=np.sin(t); g=np.exp(l)
        A[:,i,i]=g*c; A[:,i,j]=-g*ss
        A[:,j,i]=g*ss; A[:,j,j]=g*c
        L[:,i,i]=c/g; L[:,i,j]=ss/g
        L[:,j,i]=-ss/g; L[:,j,j]=c/g
    ww=w[start:end]
    means=np.einsum("nij,j->ni",A,mu)+beta[start:end]
    covs=A@C@np.swapaxes(A,1,2)
    EA+=np.einsum("n,nij->ij",ww,A)
    Em+=ww@means
    Ecov+=np.einsum("n,nij->ij",ww,covs)
    Emm+=np.einsum("n,ni,nj->ij",ww,means,means)
    EL+=np.einsum("n,nij->ij",ww,L)
    ELbeta+=np.einsum("n,nij,nj->i",ww,L,beta[start:end])
K=Ecov+Emm-np.outer(Em,Em)
K=(K+K.T)/2
cross=C@EA.T
B=np.linalg.solve(K,cross.T).T
Ce=C-cross@np.linalg.solve(K,cross.T)
Ce=(Ce+Ce.T)/2
out={name:np.array(W[name],dtype=np.float64,copy=True)
     for name in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=Em.astype(np.float64)
out["P"]=(np.array(W["P"])@B).astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/posterior_affine.npz",EA=EA,Em=Em,K=K,B=B,Ce=Ce,
         Ecov=Ecov,EL=EL,ELbeta=ELbeta)
print("Adapted mean:",Em)
print("Mean forward transform blocks:")
for ij in planes:
    print(EA[np.ix_(ij,ij)])
print("Posterior source reconstruction error eigenvalues:",np.linalg.eigvalsh(Ce))
P=np.array(W["P"])
print("Whitened reconstruction error trace:",np.trace(P@Ce@P.T))
print("Total whitened source variance:",np.trace(P@C@P.T))
print("Whitened reconstruction error eigenvalues:",np.linalg.eigvalsh(P@Ce@P.T))
print("Classifier layers unchanged:",
      all(np.array_equal(out[k],W[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
print("File saved:", "/work/answer.npz")
