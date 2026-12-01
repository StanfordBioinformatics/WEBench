# WHY: Construct and assess a weight-only covariance metric using stored BN statistics and adjacent filter products.
import numpy as np
from scipy.special import ndtr
from scipy.optimize import nnls
F=np.load("/work/folded.npz")
A,b,B=[F[k] for k in ("A","b","B")]
g5=np.asarray(W["bn5_gamma"])
t5=np.asarray(W["bn5_beta"])/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
p5=ndtr(t5)
mu5=g5*(phi5+t5*p5)
var5=g5*g5*((1+t5*t5)*p5+t5*phi5)-mu5*mu5
A5=np.load("/work/geometry.npz")["A5"]
U5=A5/np.linalg.norm(A5,axis=1,keepdims=True)
G5=U5@U5.T
# PSD parameter metric: first two powers of normalized filter Gram, plus a diagonal remainder.
C5=np.outer(g5*p5,g5*p5)*G5+0.5*np.outer(g5*phi5,g5*phi5)*(G5**2)
C5+=np.diag(np.maximum(var5-np.diag(C5),1e-6))
off=np.arange(-3,4)
mask=((np.arange(8)[:,None]+off[None,:]>=0)&(np.arange(8)[:,None]+off[None,:]<8)).astype(float)
coverage=mask.T@mask/8
coverage_mean=mask.mean(axis=0)
Cm=coverage-np.outer(coverage_mean,coverage_mean)
Af=A.reshape(128,128,7).transpose(0,2,1)
mean_rows=Af@mu5
Gmean=mean_rows@Cm@mean_rows.T
target=np.asarray(W["bn6_gamma"])**2
rhos=[0.,0.25,0.5,0.75,0.9,1.]
grams=[]
labels=[]
for typ,C in [("filter",C5),("diagonal",np.diag(var5))]:
    for rho in rhos:
        R=rho**np.abs(off[:,None]-off[None,:])
        K=R*coverage
        GC=np.einsum("itc,cd,jtd->ij",Af,C,Af,optimize=True) if rho==0 else None
        # Full Kronecker metric, in (vertical offset, input channel) order.
        metric=np.kron(K,C)
        aa=Af.reshape(128,-1)
        GG=aa@metric@aa.T
        grams.append(GG)
        labels.append((typ,rho))
Z=np.column_stack([np.diag(G) for G in grams])
rhs=target-np.diag(Gmean)
# Nonnegative least squares is between weight-derived matrices and stored BN variances only.
coef,res=nnls(Z/target[:,None],rhs/target)
Gfit=Gmean+sum(v*G for v,G in zip(coef,grams))
print("BN-derived layer5 means/variances",np.quantile(mu5,[0,.25,.5,.75,1]),np.quantile(var5,[0,.25,.5,.75,1]))
print("variance-metric coefficients",[(lab,float(v)) for lab,v in zip(labels,coef) if v>1e-7])
print("relative BN variance residual rms",np.sqrt(np.mean(((np.diag(Gfit)-target)/target)**2)))
print("modeled/stored variance ratios",np.quantile(np.diag(Gfit)/target,[0,.1,.25,.5,.75,.9,1]))
print("boundary-mean variance fraction",np.quantile(np.diag(Gmean)/target,[0,.25,.5,.75,1]))
# The correlation metric is normalized to the source's stored BN6 variances.
q=np.sqrt(np.diag(Gfit))
Kcorr=Gfit/np.outer(q,q)
ev,Q=np.linalg.eigh(Kcorr)
ev=np.maximum(ev,1e-12)
order=np.argsort(ev)[::-1]
ev,Q=ev[order],Q[:,order]
U=Q*np.sqrt(ev)
print("incoming metric spectrum energy",[(r,float(ev[:r].sum()/ev.sum())) for r in (8,16,24,32,48,64)])
D=F["D"]
Dc=D-D.mean(axis=0,keepdims=True)
H=Dc.T@Dc
H=0.5*(H+np.diag(np.diag(H)))
H*=128/np.trace(H)
eh,Qh=np.linalg.eigh(H)
S=(Qh*np.sqrt(eh))@Qh.T
C=S@B@np.diag(W["bn6_gamma"])
for degree in (1,2):
    E=np.linalg.eigvalsh(C@(Kcorr**degree)@C.T)[::-1]
    E=np.maximum(E,0)
    print("weighted parameter tensor degree",degree,"rank energies",[float(E[:r].sum()/E.sum()) for r in (8,12,16,24)])
np.savez("/work/bn_metric.npz",U=U,Kcorr=Kcorr,ev=ev,S=S,H=H,C=C,
         gamma=np.asarray(W["bn6_gamma"]),beta=np.asarray(W["bn6_beta"]),
         mu5=mu5,var5=var5,C5=C5,Gfit=Gfit,coef=coef)
