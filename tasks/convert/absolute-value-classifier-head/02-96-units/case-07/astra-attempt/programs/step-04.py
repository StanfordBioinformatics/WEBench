# WHY: Construct the target analytically from weight products, SVDs, and box bounds—not behavioral fitting.
import numpy as np
z=np.load('/work/source_arrays.npz')
w,b,a,c,lo,hi=[z[k] for k in ['w','b','a','c','lo','hi']]
lab=np.load('/work/structure.npz')['labels']
u=np.column_stack((w,b))
cancel_groups=[]
normal_groups=[]
for k in np.unique(lab):
    ids=np.flatnonzero(lab==k)
    sc=np.linalg.norm(u[ids],axis=1)
    coeff=a[:,ids]*sc[None,:]
    ratio=np.linalg.norm(coeff.sum(axis=1))/np.linalg.norm(coeff,axis=0).sum()
    if len(ids)>1 and ratio<0.02:
        cancel_groups.append(ids)
    else:
        normal_groups.append(ids)
linear=np.array([13,16,27,35,42,44,66,69,102,106,110])
vv=[]; dd=[]; cc=[]
merge_residuals=[]
for ids in normal_groups:
    if len(ids)==1 and ids[0] in linear:
        continue
    if len(ids)==1:
        i=ids[0]
        vv.append(w[i]); dd.append(b[i]); cc.append(0.5*a[:,i])
    else:
        orient=np.sign(u[ids]@u[ids[0]])
        product=0.5*a[:,ids]@(orient[:,None]*u[ids])
        left,sing,right=np.linalg.svd(product,full_matrices=False)
        vv.append(right[0,:128])
        dd.append(right[0,128])
        cc.append(sing[0]*left[:,0])
        merge_residuals.append((ids.tolist(),float(np.linalg.norm(sing[1:]))))
V=np.array(vv); d=np.array(dd); C=np.array(cc).T
L=0.5*a@w+0.5*a[:,linear]@w[linear]
k=c+0.5*a@b+0.5*a[:,linear]@b[linear]
bound=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.0-bound
V=np.vstack((V,L))
d=np.concatenate((d,shift))
C=np.column_stack((C,np.eye(12)))
e=k-shift
assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
np.savez('/work/answer.npz',V=V,d=d,C=C,e=e)
np.savez('/work/design.npz',linear=linear,cancel=np.concatenate(cancel_groups))
print('Cancelled groups:',[ids.tolist() for ids in cancel_groups])
print('Linearized source indices:',linear.tolist())
print('Nonlinear units:',len(vv),'affine carrier units:',12)
print('Largest discarded singular value residual among merged products:',
      max(r for _,r in merge_residuals))
print('Largest submitted magnitude:',max(np.max(np.abs(t)) for t in [V,d,C,e]))
print('Affine carrier minimum preactivation bounds:',bound+shift)
rng=np.random.default_rng(1606)
order=rng.permutation(512)
np.save('/work/test_order.npy',order)
x=np.load('/work/calibration.npy')
np.save('/work/probe00.npy',x[order[:8]])
print('First probe calibration indices:',order[:8].tolist())
