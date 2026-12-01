# WHY: Construct padding-aware weight Gram matrices and compare their diagonals with stored BN variance parameters.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load('/work/tensor_source.npz')
K=np.asarray(W['conv6_w'],dtype=float).reshape(128,128,7)
G5=np.load('/work/weight_structure.npz')['G5']
gam5=np.asarray(W['bn5_gamma'],float); bet5=np.asarray(W['bn5_beta'],float)
t=bet5/gam5; ph=np.exp(-t*t/2)/np.sqrt(2*np.pi)
mu=gam5*ph+bet5*ndtr(t)
var=(gam5**2+bet5**2)*ndtr(t)+gam5*bet5*ph-mu*mu
# A polynomial kernel of preceding filter inner products, with diagonal
# scales supplied by BN5. This remains a computation on weights.
Ch=np.outer(gam5*ndtr(t),gam5*ndtr(t))*G5
for n in range(2,13):
    coeff=gam5*ph*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n))
    Ch+=np.outer(coeff,coeff)*G5**n
Ch+=np.diag(np.maximum(var-np.diag(Ch),0))
lag=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
offset=np.arange(7)-3
valid=((np.arange(8)[:,None]+offset[None,:]>=0)&
       (np.arange(8)[:,None]+offset[None,:]<8)).astype(float)
overlap=valid.T@valid/8
posmean=np.einsum('ick,c,rk->ir',K,mu,valid)
meanpred=np.asarray(W['conv6_b'])+posmean.mean(1)
meantrue=np.asarray(W['bn6_mean'])
print('BN6 mean weight-consistency RMS',np.sqrt(np.mean((meanpred-meantrue)**2)),
      'true RMS',np.sqrt(np.mean(meantrue**2)))
boundary=(posmean-posmean.mean(1)[:,None])
boundary=boundary@boundary.T/8
vars6=np.asarray(W['bn6_var'],float)
print('boundary diagonal fraction',np.quantile(np.diag(boundary)/vars6,[0,.1,.5,.9,1]))
allS={}
for eta in [0,.5,1]:
    ch=(1-eta)*np.diag(var)+eta*Ch
    for rho in [.3,.5,.7,.85,.95]:
        sp=(rho**lag)*overlap
        Gr=np.einsum('ick,cd,jdl,kl->ij',K,ch,K,sp,optimize=True)+boundary
        pred=np.diag(Gr)
        ratio=pred/vars6
        rms=np.sqrt(np.mean(np.log(ratio)**2))
        print('eta/rho',eta,rho,'ratio .1/.5/.9',np.round(np.quantile(ratio,[.1,.5,.9]),3),
              'log RMS',round(rms,4))
        rr=np.sqrt(pred); Corr=Gr/rr[:,None]/rr[None,:]
        S=D['gamma'][:,None]*D['gamma'][None,:]*Corr+np.outer(D['beta'],D['beta'])
        allS[f'e{eta}_r{rho}']=S
np.savez('/work/padding_metrics.npz',**allS)
np.savez('/work/metric_components.npz',K=K,Ch=Ch,var=var,boundary=boundary,
         overlap=overlap,lag=lag,vars6=vars6)
