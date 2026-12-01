# WHY: Construct PSD metrics from adjacent-layer weights and compare their diagonals with stored BN variances.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import nnls
D=np.load("/work/source_weights.npz")
W5=D["conv5_w"].astype(float)[:,:,0,:]
W6=D["conv6_w"].astype(float)[:,:,:,0]/np.sqrt(D["bn6_var"].astype(float)+1e-5)[:,None,None]
g5=D["bn5_gamma"].astype(float)
t5=-D["bn5_beta"].astype(float)/g5
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=phi-t5*ndtr(-t5)
v5=g5*g5*((1+t5*t5)*ndtr(-t5)-t5*phi-m5*m5)
coeff=np.column_stack([ndtr(-t5)]+[phi*eval_hermitenorm(m-2,t5)/np.sqrt(factorial(m)) for m in range(2,13)])
coeff*=g5[:,None]
def channel_metric(A):
    C=A@A.T
    C/=np.sqrt(np.outer(np.diag(C),np.diag(C)))
    H=sum((coeff[:,m-1,None]*coeff[None,:,m-1])*C**m for m in range(1,13))
    scale=np.sqrt(v5/np.diag(H))
    return H*scale[:,None]*scale[None,:]
C5s={"independent":np.diag(v5),
     "filter":channel_metric(W5.reshape(128,-1)),
     "sum":channel_metric(W5.sum(2))}
offs=np.arange(-3,4)
padding=np.array([[max(0,min(7,7-i,7-j)-max(0,-i,-j)+1)/8 for j in offs] for i in offs])
grams=[];names=[]
for name,C5 in C5s.items():
    blocks=np.einsum("oiv,ij,pju->opvu",W6,C5,W6,optimize=True)
    for rho in [0.0,0.3,0.6,0.8,0.95,1.0]:
        spatial=rho**np.abs(offs[:,None]-offs[None,:])
        gram=np.einsum("opvu,vu->op",blocks,spatial*padding)
        grams.append(gram);names.append(f"{name}_{rho}")
        print(names[-1],"diagonal quantiles",np.round(np.percentile(np.diag(gram),[0,25,50,75,100]),3))
B=np.column_stack([np.diag(a) for a in grams])
# Parameter-only fit: nonnegative combination of PSD weight Grams to the unit BN-standardized variance diagonal.
coef,res=nnls(np.vstack([B,0.08*np.eye(len(grams))]),np.r_[np.ones(128),np.zeros(len(grams))])
Kfit=sum(c*a for c,a in zip(coef,grams))
print("metric coefficients",[(n,float(c)) for n,c in zip(names,coef) if c>1e-5])
print("variance-diagonal relative RMS",np.linalg.norm(np.diag(Kfit)-1)/np.sqrt(128))
print("fitted diagonal quantiles",np.percentile(np.diag(Kfit),[0,25,50,75,100]))
sc=np.sqrt(np.diag(Kfit))
Kfit/=sc[:,None]*sc[None,:]
old=np.load("/work/weight_metrics.npz")
Kold=sum(old[n] for n in ["raw","chain","dc","dcchain"])/4
mask=np.triu(np.ones((128,128),bool),1)
print("correlation with equal mixture",np.corrcoef(Kfit[mask],Kold[mask])[0,1])
print("nearest cosine",np.percentile((Kfit-2*np.eye(128)).max(1),[0,25,50,75,100]))
print("eigenvalue range",np.linalg.eigvalsh(Kfit)[[0,-1]])
np.savez("/work/bn_weight_metric.npz",K=Kfit,coefficients=coef,names=np.array(names),gram_diagonals=B)
