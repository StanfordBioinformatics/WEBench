# WHY: Improve the algebraic factorization with weight-only restarts and inspect a metric formed from layer-5 filter products.
import sys,time
import numpy as np
sys.path.insert(0,'/work')
from tensor_compress import TensorCompression,coeff
from scipy.special import ndtr
w=dict(np.load('/work/source_weights.npz'))
engine=TensorCompression(w)
best=(float('inf'),None)
losses=[]
for seed in range(16):
    res=engine.optimize(seed=seed,maxiter=700)
    losses.append(res.fun)
    if res.fun<best[0]:best=(res.fun,res.x.copy())
print('raw losses',np.round(losses,6))
engine.report(best[1])
np.save('/work/tensor_raw_best.npy',best[1])
np.savez('/work/tensor_raw_best.npz',**engine.arrays(best[1]))
np.savez('/work/answer.npz',**engine.arrays(best[1]))
loss,Q,t,D,K=engine.objective(best[1],ret=True)
P=Q@engine.Xinv
print('mixing coefficient norms',np.percentile(np.linalg.norm(P,axis=1),[0,25,50,75,100]))
print('outgoing sums source/candidate',np.linalg.norm(engine.Fg.sum(axis=1)),
      np.linalg.norm((D*engine.outscale[:,None]).sum(axis=1)))
arrays=engine.arrays(best[1])
print('fc1 bias change',np.percentile(arrays['fc1_b']-w['fc1_b'],[0,25,50,75,100]))
print('candidate filter norms',np.percentile(np.linalg.norm(arrays['conv6_w'].reshape(28,-1),axis=1),[0,25,50,75,100]))

A5=w['conv5_w'].reshape(128,-1)
V5=A5/np.linalg.norm(A5,axis=1)[:,None]
R5=V5@V5.T
a5,_=coeff(w['bn5_beta']/w['bn5_gamma'],12)
C5=np.zeros((128,128))
for p in range(12):
    c=w['bn5_gamma']*a5[p]
    C5+=np.outer(c,c)*R5**(p+1)
t5=w['bn5_beta']/w['bn5_gamma']
ph=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
v5=w['bn5_gamma']**2*((1+t5*t5)*ndtr(t5)+t5*ph-(ph+t5*ndtr(t5))**2)
C5+=np.diag(np.maximum(0,v5-np.diag(C5)))
B=w['conv6_w'].reshape(128,128,7)
metrics={}
for rho in [0.,.35,.6]:
    Cov=np.zeros((128,128))
    for u in range(7):
        for v in range(7):
            off=abs(u-v)
            if off==0: Cu=C5
            else:
                Cu=np.zeros((128,128))
                for p in range(12):
                    c=w['bn5_gamma']*a5[p]
                    Cu+=np.outer(c,c)*(R5*rho**off)**(p+1)
            du=u-3;dv=v-3
            padfac=(8-max(0,du,dv)+min(0,du,dv))/8
            Cov+=padfac*B[:,:,u]@Cu@B[:,:,v].T
    ratios=np.diag(Cov)/w['bn6_var']
    C=Cov/np.sqrt(np.diag(Cov)[:,None]*np.diag(Cov)[None,:])
    Dcos=C.copy();np.fill_diagonal(Dcos,-2)
    print('upstream rho',rho,'std-ratio',np.percentile(np.sqrt(ratios),[0,25,50,75,100]),
          'nearest cosine',np.max(Dcos,axis=1).mean(),
          'BN variance correlation',np.corrcoef(np.diag(Cov),w['bn6_var'])[0,1])
    metrics[f'path_{rho}']=C
metrics['raw']=engine.C
np.savez('/work/weight_metrics.npz',**metrics)
