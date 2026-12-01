# WHY: Inspect weight distributions and weakly connected units as weight-only references for fine-tuning shifts.
import numpy as np
D=np.load('/work/source_head.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
q=[0,.05,.1,.25,.5,.75,.9,.95,1]
print('fc2 row quantiles',q)
print(np.quantile(B,q,axis=1).T)
BC=B-B.mean(0)
strength=np.linalg.norm(BC,axis=0)
print('centered output strength quantiles',np.quantile(strength,q))
ix=np.argsort(strength)[:20]
print('weak units: idx, strength, Amean, Anorm, b')
print(np.c_[ix,strength[ix],A.mean(1)[ix],np.linalg.norm(A,axis=1)[ix],b[ix]])
print('weak output weights')
print(B[:,ix])
print('strong output row quantiles (top 96 units by centered norm)')
sel=np.argsort(strength)[32:]
print(np.quantile(B[:,sel],q,axis=1).T)
print('correlation fc1 rows with sum of source/target outputs')
src=[0,4,5,6,8,11]; tar=[3,9]; una=[1,2,7,10]
for label,x in [('src-tar',B[src].mean(0)-B[tar].mean(0)),('src-una',B[src].mean(0)-B[una].mean(0)),('tar-una',B[tar].mean(0)-B[una].mean(0))]:
    print(label,np.corrcoef(x,A.mean(1))[0,1],np.polyfit(x,A.mean(1),1))
print('Trunk last-layer and attention statistics')
for k in ['conv5_w','conv5_b','conv6_w','conv6_b','attn_q']:
    a=np.asarray(W[k])
    print(k,a.shape,np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
np.savez('/work/trunk_summary.npz',conv5_b=np.asarray(W['conv5_b']),conv6_b=np.asarray(W['conv6_b']),attn_q=np.asarray(W['attn_q']))
