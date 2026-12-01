# WHY: Optimize a covariance prior against weight norms alone, using the folded-BN
# normalization prior. No images, outputs, or activations enter this calculation.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/original.npz")
old=np.load("/work/operator_grams.npz")
B=old["B"]; n=64
K=z["conv1_w"].reshape(32,3,15)
ho=np.arange(-1,2); wo=np.arange(-2,3)
positions=np.arange(32)*2
V=[]
for h in positions:
    for w in positions:
        V.append(np.outer((h+ho>=0)&(h+ho<64),(w+wo>=0)&(w+wo<64)).ravel())
V=np.array(V,dtype=float)
vbar=V.mean(0)
P=V.T@V/len(V)-np.outer(vbar,vbar)
S=np.einsum("bci,i->bc",K,vbar)
theta=np.linalg.lstsq(np.column_stack([-S,np.ones(32)]),z["conv1_b"],rcond=None)[0]
mu=theta[:3]
mean_var=np.einsum("bci,c,ij,bdj,d->b",K,mu,P,K,mu)
def gram_axis(A, offsets):
    out=np.zeros((len(offsets),len(offsets)))
    for i,a in enumerate(offsets):
        for j,b in enumerate(offsets):
            ia=positions+a; ib=positions+b
            ok=(ia>=0)&(ia<n)&(ib>=0)&(ib<n)
            out[i,j]=A[ia[ok],ib[ok]].sum()/32
    return out
scales=np.geomspace(.35,32,64)
dist=np.arange(n)[:,None]-np.arange(n)[None,:]
Gs=[]; Hs=[]; Qs=[]; blurvar=[]
for s in scales:
    C=np.exp(-.5*(dist/s)**2)
    BC=B@C; BCB=BC@B.T
    Gs.append(np.kron(gram_axis(BCB,ho),gram_axis(BCB,wo)))
    Hs.append(np.kron(gram_axis(BC,ho),gram_axis(BC,wo)))
    Qs.append(np.kron(gram_axis(C,ho),gram_axis(C,wo)))
    blurvar.append((np.trace(BCB)/n)**2)
Gs,Hs,Qs=map(np.array,(Gs,Hs,Qs))
def calc(t):
    exponent,rho,logamp=t
    weights=scales**exponent; weights/=weights.sum()
    Q=np.einsum("s,sij->ij",weights,Qs)
    C=np.exp(logamp)*(rho*np.ones((3,3))+(1-rho)*np.eye(3))
    norms=np.einsum("bci,cd,ij,bdj->b",K,C,Q,K)+mean_var
    return norms,weights,C
def objective(t):
    norms,_,_=calc(t)
    return np.log(norms)
fit=least_squares(objective,[.8,.93,0.],bounds=([0,.5,-2],[1.75,.995,2]),
                  loss="soft_l1",f_scale=.2,xtol=1e-12,ftol=1e-12,gtol=1e-12)
norms,weights,C=calc(fit.x)
G=np.einsum("s,sij->ij",weights,Gs)
H=np.einsum("s,sij->ij",weights,Hs)
Q=np.einsum("s,sij->ij",weights,Qs)
print("mean standardized",mu,"photo center",(mu+2)/4,"common BN offset",theta[3])
print("fit exponent, RGB correlation, log covariance amplitude",fit.x)
print("covariance prior",C)
print("filter squared norms",np.round(norms,4),"log spread",np.std(np.log(norms)))
print("blur variance multiplier",weights@np.array(blurvar))
print("mean-padding variance",np.round(mean_var,4))
np.savez("/work/weight_prior.npz",mean=mu,color_cov=C,scale_weights=weights,
         scales=scales,G=G,H=H,Q=Q,P=P,vbar=vbar,D=old["D"],
         blurvar=weights@np.array(blurvar),fit=fit.x,filter_norms=norms)
