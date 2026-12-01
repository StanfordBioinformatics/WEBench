# WHY: Analyze unit bounds and the rank of a proposed affine remainder using only weights, domain bounds, and saved feature moments.
import numpy as np
S=np.load('/work/source_arrays.npz'); M=np.load('/work/moments.npz')
W0,b,A=S['src_W'],S['src_b'],S['src_A']
lo,hi=S['box_lo'],S['box_hi']
mu,cov=M['mu'],M['cov']
B=np.c_[W0,b]; n=np.linalg.norm(B,axis=1)
lab=np.load('/work/labels.npy')
cancel=[]
for k in np.unique(lab):
    ids=np.where(lab==k)[0]
    coeff=A[:,ids]*n[ids]
    if np.linalg.norm(coeff.sum(axis=1)) < .03*np.linalg.norm(coeff,axis=0).sum():
        cancel.extend(ids)
positive=np.array([1,6,13,33,48,54,65,93,99,117,123,126])
negative=np.array([3,60,72,76,102,116,119])
print("cancelling",cancel,"positive",positive,"negative",negative)
zlo=np.maximum(W0,0)@lo+np.minimum(W0,0)@hi+b
zhi=np.maximum(W0,0)@hi+np.minimum(W0,0)@lo+b
for label,ids in [('positive',positive),('negative',negative),('cancel',cancel)]:
    print(label)
    for i in ids:
        print(i,"b",round(b[i],6),"box",np.round([zlo[i],zhi[i]],5),
              "positiveW",sum(W0[i]>0),"l1 +/-",np.round([np.maximum(W0[i],0).sum(),-np.minimum(W0[i],0).sum()],5),
              "A norm",round(np.linalg.norm(A[:,i]),6))
F=.5*A@B
F+=.5*A[:,positive]@B[positive]
F-=.5*A[:,negative]@B[negative]
# Keep the exact half-affine contribution of the nearly cancelling pairs.
L=F[:,:128]
ev,Q=np.linalg.eigh(cov)
sqrtcov=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
print("affine singular values raw",np.linalg.svd(L,compute_uv=False))
print("affine singular values covariance weighted",np.linalg.svd(L@sqrtcov,compute_uv=False))
print("cov singular values",np.linalg.eigvalsh(cov)[::-1][:30])
print("positive-unit effective output Gram")
coeff=A[:,positive]*np.linalg.norm(W0[positive],axis=1)
print(np.round(coeff.T@coeff,5))
np.savez('/work/structural_sets.npz',positive=positive,negative=negative,cancel=np.array(cancel),F=F)
