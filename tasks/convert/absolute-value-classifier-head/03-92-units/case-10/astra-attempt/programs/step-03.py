# WHY: Analyze projection moments and covariance-weighted affine ranks to design compression from weight tensors, not behavioral examples.
import numpy as np
z=np.load('/work/source_arrays.npz'); S=z['S']; b=z['b']; A=z['A']
st=np.load('/work/statistics.npz'); mu=st['mu']; cov=st['cov']
g=np.load('/work/group_analysis.npz'); lab=g['labels']; r=g['r']; T=g['T']; B=g['B']; m=g['m']; sd=g['sd']
for k in range(lab.max()+1):
    ix=np.where(lab==k)[0]
    if len(ix)>1:
        print("pair",ix,"mean/sd",np.round(m[ix]/sd[ix],4),
              "proj sd",np.round(sd[ix]/r[ix],4),
              "abs-strength",round(np.linalg.norm(B[:,ix].sum(axis=1))/2,6))
ev,Q=np.linalg.eigh(cov); H=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
print("raw linear covariance singular values", np.linalg.svd((A@S/2)@H,compute_uv=False))
positive=[3,14,22,42,71,74,93,98,105,112,120,82]
negative=[16,38,67]
cancel=[[0,33],[9,123],[28,90],[73,94]]
for pos,neg,name in [(positive,negative,'12pos3neg'),(positive,[],'12pos'),
                      (positive[:11],negative,'11pos3neg'),
                      (positive[:11],[67],'11pos1neg')]:
    L=A@S/2
    for i in pos: L+=np.outer(A[:,i],S[i])/2
    for i in neg: L-=np.outer(A[:,i],S[i])/2
    print(name,"nonlinear count",96-len(pos)-len(neg),
          "affine covariance singular values",np.round(np.linalg.svd(L@H,compute_uv=False),7))
print("weight+bias ratios singles top")
for i in np.where(np.bincount(lab)[lab]==1)[0]:
    rat=abs(b[i])/np.linalg.norm(S[i])
    if rat>.3: print(i, round(rat,4), "A*W",round(np.linalg.norm(A[:,i])*np.linalg.norm(S[i]),5))
