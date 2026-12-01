# WHY: Analyze receptive-field smoothness and class-contrast geometry using weights only.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load("/work/source_weights.npz")
W1,W2,W3=[w[k] for k in ("W1","W2","W3")]
X=W1.reshape(128,28,28)
G=W1@W1.T
for sigma in [0,.7,1.4,2.8]:
    if sigma==0:
        F=W1
    else:
        F=gaussian_filter(X,sigma=(0,sigma,sigma),mode="constant").reshape(128,784)
        # Normalize the interior filtering kernel to unit squared norm.
        axis=np.arange(-int(4*sigma+.5),int(4*sigma+.5)+1)
        k=np.exp(-axis**2/(2*sigma**2)); k/=k.sum()
        F=F/np.sum(k*k)
    K=F@F.T
    d=np.sqrt(np.diag(K))
    corr=np.clip(K/np.outer(d,d),-1,1)
    C=(np.outer(d,d)/(2*np.pi))*(np.sqrt(np.maximum(0,1-corr*corr))+
        (np.pi-np.arccos(corr))*corr-1)
    s=np.linalg.eigvalsh(C)[::-1]
    T=W3@W2
    D=T@C@T.T
    ds=np.sqrt(np.maximum(0,np.diag(D)[:,None]+np.diag(D)[None,:]-2*D))
    print("smoothness",sigma,"row-scale quantiles",np.round(np.quantile(d,[.1,.5,.9]),3),
          "feature-covariance rank6 fraction",round(s[:6].sum()/s.sum(),4))
    print("contrast distances:",np.round(ds,2))
print("W3 row cosine:")
n=np.linalg.norm(W3,axis=1)
print(np.round(W3@W3.T/np.outer(n,n),2))
