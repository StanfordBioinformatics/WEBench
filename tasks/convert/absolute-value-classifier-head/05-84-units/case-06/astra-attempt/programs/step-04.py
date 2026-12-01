# WHY: Construct the target analytically from weight merging, fixed-sign approximations, and covariance-weighted affine SVD.
import numpy as np
s=np.load('/work/source_data.npz'); t=np.load('/work/stats.npz'); gr=np.load('/work/grouping.npz')
w,b,a,c,lo,hi=[s[k] for k in ['w','b','a','c','lo','hi']]
mu,cov=t['mu'],t['cov']
labels=gr['labels']
groups=[np.flatnonzero(labels==i) for i in range(labels.max()+1)]
cancel={tuple(g) for g in gr['cancel']}
z=np.c_[w,b]; zn=np.linalg.norm(z,axis=1); u=z/zn[:,None]
mean=w@mu+b; sd=np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w))
pos=[]; neg=[]; nonlinear=[]
for g in groups:
    if tuple(g) in cancel: continue
    if len(g)==1 and abs(mean[g[0]]/sd[g[0]])>1.4:
        (pos if mean[g[0]]>0 else neg).append(g[0])
    else:
        nonlinear.append(g)
# Exact ReLU-to-absolute affine part; sign-fixed terms add signed affine contributions.
L=.5*a@w
intercept=c+.5*a@b
if pos:
    L+=.5*a[:,pos]@w[pos]
    intercept+=.5*a[:,pos]@b[pos]
if neg:
    L-=.5*a[:,neg]@w[neg]
    intercept-=.5*a[:,neg]@b[neg]
rows=[]; cols=[]
for g in nonlinear:
    aligned=u[g].copy()
    signs=np.sign(aligned@aligned[0]); signs[signs==0]=1
    aligned*=signs[:,None]
    B=.5*a[:,g]*zn[g]
    out=B.sum(axis=1)
    # Project the aligned weight tensor onto its summed output direction.
    weights=(out@B)/(out@out)
    direction=weights@aligned
    rows.append(direction)
    cols.append(out)
rows=np.array(rows); cols=np.array(cols).T
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
U,sv,R=np.linalg.svd(L@root,full_matrices=False)
rank=84-len(rows)
Ur=U[:,:rank]
# Output-space projection is equivalent to covariance-weighted rank truncation.
linear_rows=Ur.T@L
Lhat=Ur@linear_rows
# Force each affine carrier's absolute-value argument positive throughout the box.
linear_min=np.maximum(linear_rows,0)@lo+np.minimum(linear_rows,0)@hi
linear_bias=1.-linear_min
V=np.vstack([rows[:,:128],linear_rows])
d=np.r_[rows[:,128],linear_bias]
C=np.column_stack([cols,Ur])
e=intercept+(L-Lhat)@mu-Ur@linear_bias
assert V.shape==(84,128) and C.shape==(12,84)
assert all(np.all(np.isfinite(x)) and abs(x).max()<1e12 for x in [V,d,C,e])
np.savez('/work/answer.npz',V=V.astype(np.float64),d=d.astype(np.float64),C=C.astype(np.float64),e=e.astype(np.float64))
np.savez('/work/design.npz',pos=pos,neg=neg,L=L,intercept=intercept,Lhat=Lhat,sv=sv,
         nonlinear_labels=np.array([labels[g[0]] for g in nonlinear]),rank=rank)
print('nonlinear / affine units:',len(rows),rank)
print('positive-sign approximations:',pos)
print('negative-sign approximations:',neg)
print('affine singular values:',sv)
print('weighted affine RMS residual:',np.linalg.norm(sv[rank:])/np.sqrt(12))
print('affine carrier lower bounds:',linear_min+linear_bias)
print('largest parameter magnitudes:',{k:float(abs(x).max()) for k,x in [('V',V),('d',d),('C',C),('e',e)]})
# Select fixed, uniformly shuffled calibration inputs for verification, not fitting.
cal=np.load('/work/calibration.npy')
order=np.random.default_rng(5705).permutation(len(cal))
np.save('/work/verification_order.npy',order)
for k in range(48):
    np.save(f'/work/verify_{k:02d}.npy',cal[order[8*k:8*k+8]])
print('Saved answer and fixed verification batches.')
