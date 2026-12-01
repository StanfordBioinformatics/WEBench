# WHY: Bound the final algebraic correction in a weight-operator norm, rather than only in parameter norm.
import numpy as np
old=np.load('/work/answer_before_global_alignment.npz')
g=np.load('/work/global_alignment_summary.npz')
al=np.load('/work/alignment_summary.npz')
ans={k:old[k].copy() for k in old.files}
delta=g['delta'].copy()
G=g['head_gram']; beta=al['newbeta'][:24]
gamma=np.sqrt(np.maximum(np.diag(G),1e-12))
c=1/np.sqrt(2*np.pi)
m=.5*(beta+np.sqrt(beta*beta+4*c*c*gamma*gamma))
p=np.clip(m/np.maximum(2*m-beta,.02),.02,.98)
effective=ans['f2_w'][:,:24]*p[None,:]-ans['f2_w'][:,24:]*(1-p[None,:])
baseline=np.sqrt(max(0,float(np.sum((effective@G)*effective))))
change=np.sqrt(max(0,float(np.sum((delta@G)*delta))))
scale=min(1.,.15*baseline/max(change,1e-15))
delta*=scale
ans['f2_w'][:,:24]+=delta
ans['f2_w'][:,24:]-=delta
ans['f2_b']-=delta@beta
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
print('Original operator-relative correction',change/baseline)
print('Retained correction fraction',scale)
print('Final operator-relative correction',scale*change/baseline)
bound=np.full(3,100.)
for i in range(1,5):
    bound=np.abs(ans[f'c{i}_w']).sum((2,3))@bound+np.abs(ans[f'c{i}_b'])
bound=np.abs(ans['f1_w'])@np.repeat(bound,64)+np.abs(ans['f1_b'])
bound=np.abs(ans['f2_w'])@bound+np.abs(ans['f2_b'])
print('Updated domain magnitude bound',bound.max())
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in ans.values())
assert sum(v.size for v in ans.values())==69434
