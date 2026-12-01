# WHY: Compute a weight-only affine-margin allocation and its stability under centering priors.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=4,suppress=True,linewidth=180)
coverage=1-np.abs(np.arange(7)-3)/8
basew=W["base_conv6_w"][:,:,:,0]
C0=np.einsum("oik,k->oi",basew,coverage)
coef=np.linalg.lstsq(np.c_[C0.sum(1),np.ones(128)],W["base_conv6_b"],rcond=None)[0]
mu_prior=-coef[0]
print("uniform centering prior",mu_prior,"affine offset",coef[1])
store={"coverage":coverage,"mu_prior":np.array(mu_prior),"offset":np.array(coef[1])}
sets={}
for reg in [0.1,1.,10.]:
    M=np.vstack([C0,np.sqrt(reg)*np.eye(128)])
    rhs=np.r_[-W["base_conv6_b"]+coef[1],np.full(128,mu_prior*np.sqrt(reg))]
    mu=lsq_linear(M,rhs,bounds=(0,np.inf),tol=1e-10).x
    print("\nregularization",reg,"centering residual RMS",np.sqrt(np.mean((C0@mu+W["base_conv6_b"]-coef[1])**2)))
    if reg==1.:
        store["mu"]=mu
    for p in ["A","B"]:
        wp=W[p+"_conv6_w"][:,:,:,0]
        center=np.einsum("oik,k,i->o",wp,coverage,mu)+W[p+"_conv6_b"]
        scale=np.sqrt(np.einsum("oik,k->o",wp**2,coverage))
        margin=center/scale
        keep=np.sort(np.argsort(margin)[-64:])
        sets[p,reg]=set(keep)
        print(p,"retained",keep)
        print(p,"margin quantiles",np.quantile(margin,[0,.1,.25,.5,.75,.9,1]))
        if reg==1.:
            store[p+"_conv6"]=keep
            store[p+"_margin"]=margin
            d1=W[p+"_fc1_w"]-W["base_fc1_w"]
            store[p+"_fc1"]=np.sort(np.argsort(np.linalg.norm(d1,axis=1))[-64:])
for p in ["A","B"]:
    print(p,"mask overlap (0.1,1), (1,10)",len(sets[p,.1]&sets[p,1.]),len(sets[p,1.]&sets[p,10.]))
np.savez("/work/margin_design.npz",**store)
