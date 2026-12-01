# WHY: Finalize the weight-only reconstruction, preserve all unflagged parameters exactly, and write the required submission file.
import numpy as np
from scipy.fft import dct,idct
from scipy.optimize import minimize
from scipy.special import logsumexp
z=np.load('/work/source.npz')
r=np.load('/work/final_rule_comparison.npz',allow_pickle=True)
h=np.load('/work/final_high_frequency.npz')
order=r['order'];good=h['good'];bad=h['bad'];pools=r['pools']
Y=dct(z['W1'].reshape(12,2,48),norm='ortho',axis=-1)
target=r['target'];mean=r['mean'];normpred=r['normpred'];sigma=float(r['normsigma'])
higherr=float(np.mean((h['cv'][:,:,3:]-Y[good,:,3:])**2,axis=0).sum())
configs=[];preds=[]
for fix_bias,fix_dc in [(False,False),(True,False),(False,True),(True,True)]:
    allpred=[]
    for jj,j in enumerate(order):
        mus=[];vs=[]
        for models in pools:
            mus.append(np.array([m[2][jj] for m in models],float))
            vs.append(np.array([max(float(m[1]),1e-5)*(1+float(m[3][jj])) for m in models]))
        bb=h['cv'][jj] if jj<9 else h['pred'][jj-9]
        fixed_energy=float(np.sum(bb[:,3:]**2))
        fixed={}
        if fix_bias:fixed[6]=mean[jj,6]
        if fix_dc:fixed.update({0:mean[jj,0],1:mean[jj,1]})
        free=[k for k in range(7) if k not in fixed]
        def unpack(v):
            x=mean[jj].copy();x[free]=v
            for k,val in fixed.items():x[k]=val
            return x
        def obj(v):
            x=unpack(v);value=0.
            for k in free:
                value-=logsumexp(-np.log(len(mus[k]))-.5*np.log(vs[k])-.5*(x[k]-mus[k])**2/vs[k])
            sq=np.sum(x*x)+fixed_energy+higherr
            return value+.5*((sq-normpred[jj])/sigma)**2
        starts=[mean[jj,free],r['norm_mode'][jj,free]]
        for k in free:
            for val in [mus[k].min(),mus[k].max()]:
                ss=mean[jj].copy();ss[k]=val;starts.append(ss[free])
        best=None
        for st in starts:
            opt=minimize(obj,st,method='L-BFGS-B',
                         bounds=[(-.6,.6) if k==6 else (-1.5,1.5) for k in free],
                         options={'ftol':1e-11,'maxiter':200})
            if best is None or opt.fun<best.fun:best=opt
        allpred.append(unpack(best.x))
    p=np.array(allpred)
    e=np.mean((p[:9]-target)**2,axis=0)
    score=float(e@np.array([1,1,.5,.5,1/3,1/3,.2]))
    configs.append((score,fix_bias,fix_dc));preds.append(p)
    print('configuration',fix_bias,fix_dc,'weighted weight-CV error',score,'component MSE',e)
ix=int(np.argmin([c[0] for c in configs]));p=preds[ix]
print('selected',configs[ix]);print('missing summaries',p[9:])
D=h['pred'].copy()
for n in range(3):
    D[n,0,0]=p[9+n,0];D[n,1,0]=p[9+n,1]
    D[n,0,1]=p[9+n,2];D[n,1,1]=p[9+n,3]
    D[n,0,2]=p[9+n,4];D[n,1,2]=p[9+n,5]
A=z['W1'].copy();b=z['b1'].copy()
A[bad]=idct(D,norm='ortho',axis=-1).reshape(3,96)
b[bad]=p[9:,6]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
assert np.array_equal(A[good],z['W1'][good])
assert np.array_equal(b[good],z['b1'][good])
assert np.isfinite(A).all() and np.isfinite(b).all()
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
np.savez('/work/final_design.npz',configs=np.array(configs),predictions=np.array(preds),
         selected=ix,low=p,higherr=higherr,mask=mask)
print('Wrote /work/answer.npz')
print('flagged indices',bad,'row norms',np.linalg.norm(A[bad],axis=1),'biases',b[bad])
print('unflagged maximum changes',np.max(abs(A[good]-z['W1'][good])),np.max(abs(b[good]-z['b1'][good])))
