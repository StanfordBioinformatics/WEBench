# WHY: Build a predetermined family by weight-space merging, analytic ReLU conversion,
# high-margin affine replacement, and covariance-weighted low-rank decomposition of affine weights.
import numpy as np, json
from pathlib import Path
z=np.load('/work/source_arrays.npz'); S=z['S']; b=z['b']; A=z['A']; c=z['c']; lo=z['lo']; hi=z['hi']
st=np.load('/work/statistics.npz'); mu=st['mu']; cov=st['cov']
g=np.load('/work/group_analysis.npz'); lab=g['labels']
U=np.column_stack((S,b))
ev,Q=np.linalg.eigh(cov); H=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
F=np.zeros((129,129)); F[:128,:128]=H; F[:128,128]=mu; F[128,128]=1
cancel_sets=[(0,33),(9,123),(28,90),(73,94)]
cancel={i for p in cancel_sets for i in p}
positive={3,14,22,42,71,74,93,98,105,112,120,82}
negative={16,38,67}
terms=[]
merge_residuals=[]
for k in range(lab.max()+1):
    ix=np.where(lab==k)[0]
    if int(ix[0]) in cancel: continue
    if len(ix)==1:
        i=int(ix[0])
        terms.append((tuple(ix.tolist()), U[i].copy(), A[:,i].copy()/2))
    else:
        signs=np.sign(U[ix]@U[ix[0]])
        M=(A[:,ix]*signs[None,:])@U[ix]/2
        P,ss,_=np.linalg.svd(M@F,full_matrices=False)
        out=P[:,0]; direction=out@M
        if direction@U[ix[0]]<0:
            direction=-direction; out=-out
        terms.append((tuple(ix.tolist()),direction,out))
        merge_residuals.append(np.linalg.norm((M-np.outer(out,direction))@F))
specs={
    'base':[],
    'keep120':[120],
    'keep38':[38],
    'keep22':[22],
    'keep71_120':[71,120],
    'keep38_120':[38,120],
    'keep22_120':[22,120],
    'keep16':[16],
    'keep82':[82],
}
designs={}
for name,keep in specs.items():
    pos=positive-set(keep); neg=negative-set(keep)
    L=A@S/2; a=c+A@b/2
    dirs=[]; outs=[]
    for ids,direction,out in terms:
        if len(ids)==1 and ids[0] in (pos|neg):
            i=ids[0]; s=1 if i in pos else -1
            L+=s*np.outer(A[:,i],S[i])/2
            a+=s*A[:,i]*b[i]/2
        else:
            dirs.append(direction); outs.append(out)
    nonlinear=len(dirs); rank=92-nonlinear
    P,sv,_=np.linalg.svd(L@H,full_matrices=False)
    P=P[:,:rank]
    R=P.T@L
    Lr=P@R
    # Preserve the affine term's mean exactly; this is algebra on affine weights and the supplied mean.
    a=a+(L-Lr)@mu
    lower=np.maximum(R,0)@lo+np.minimum(R,0)@hi
    shift=1-lower
    V=np.vstack([np.asarray(dirs)[:,:128],R])
    d=np.concatenate([np.asarray(dirs)[:,128],shift])
    C=np.column_stack(outs+[P[:,j] for j in range(rank)])
    e=a-P@shift
    assert V.shape==(92,128) and C.shape==(12,92)
    assert all(np.isfinite(t).all() and np.abs(t).max()<=1e12 for t in [V,d,C,e])
    np.savez('/work/'+name+'.npz',V=V,d=d,C=C,e=e)
    designs[name]={'keep':keep,'positive_replaced':sorted(pos),'negative_replaced':sorted(neg),
                   'nonlinear':nonlinear,'affine_rank':rank,
                   'affine_residual_rms':float(np.sqrt(np.sum(sv[rank:]**2)/12))}
    print(name,designs[name])
print("sum covariance-weighted pair tensor residuals / sqrt(12)",
      sum(merge_residuals)/np.sqrt(12))
for pair in cancel_sets:
    i,j=pair
    ri=np.linalg.norm(U[i]); rj=np.linalg.norm(U[j])
    ti=U[i]/ri; tj=U[j]/rj
    Bi=A[:,i]*ri; Bj=A[:,j]*rj
    bound=(np.linalg.norm(Bi+Bj)*np.linalg.norm(ti@F)+np.linalg.norm(Bj)*np.linalg.norm((tj-ti)@F))/2/np.sqrt(12)
    print("discarded pair",pair,"moment Lipschitz RMS bound",bound)
Path('/work/designs.json').write_text(json.dumps(designs,indent=2))
# Fixed, reproducible calibration subsets; no network is evaluated here.
X=np.load('/work/calibration.npy')
rng=np.random.default_rng(92009)
order=rng.permutation(len(X))
np.save('/work/test_order.npy',order)
for k in range(32):
    np.save(f'/work/test16_{k:02d}.npy',X[order[16*k:16*k+16]])
for k in range(64):
    np.save(f'/work/test8_{k:02d}.npy',X[order[8*k:8*k+8]])
import shutil
shutil.copyfile('/work/base.npz','/work/answer.npz')
