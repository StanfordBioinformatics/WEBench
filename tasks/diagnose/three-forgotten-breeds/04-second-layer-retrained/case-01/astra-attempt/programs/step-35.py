# WHY: Compare conv2 weight-asymmetry summaries with three-class signatures derived from unchanged upper-layer weights.
import numpy as np, itertools
w=np.load('/work/weights.npz')
A=w['conv2_w'].reshape(64,-1)
M=[w['fc1_w'],w['conv6_w'].sum((2,3)),w['conv5_w'].sum((2,3))]
R=np.eye(96)
for g in range(4):R[g*24:(g+1)*24,g*24:(g+1)*24]+=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
M += [R,w['conv3_w'].sum((2,3))]
C=w['fc2_w']-w['fc2_w'].mean(0)
directions={}
for lam in [0,.25,.5,.75]:
    q=C.copy(); proto=np.maximum(C,0)
    for mat in M:
        q=(q*((1-lam)+lam*(proto>0)))@mat
        proto=np.maximum(proto@mat,0)
    directions[str(lam)]=q
center=A-A.mean(1,keepdims=True)
summaries={'mean':-A.mean(1),
           'central_skew':-np.mean(center**3,axis=1)/(np.mean(center**2,axis=1)+1e-9),
           'tail_03':-np.minimum(A+.3,0).mean(1),
           'tail_05':-np.minimum(A+.5,0).mean(1),
           'tail_asym03':-(np.minimum(A+.3,0)+np.maximum(A-.3,0)).mean(1)}
sets=np.array(list(itertools.combinations(range(16),3)))
records=[]
for nm,v in summaries.items():
    print('\nSummary',nm)
    for lam,D in directions.items():
        for centering in [False,True]:
            dd=D.copy();vv=v.copy()
            if centering:
                dd-=dd.mean(1,keepdims=True); vv-=vv.mean()
            # Each candidate is a sum of three weight-only class directions.
            sig=dd[sets].sum(1)
            corr=(sig@vv)/(np.linalg.norm(sig,axis=1)*np.linalg.norm(vv)+1e-12)
            order=np.argsort(corr)[::-1][:5]
            indiv=dd@vv/(np.linalg.norm(dd,axis=1)*np.linalg.norm(vv)+1e-12)
            print('gate',lam,'center',centering,'individual',np.argsort(-indiv)[:5].tolist(),
                  'triples',[(tuple(sets[k]),round(float(corr[k]),3)) for k in order[:3]])
            records.append((nm,lam,centering,corr))
# Save all signatures and summaries for audit/reproducibility.
np.savez('/work/asymmetry_signatures.npz',sets=sets,
         **{f'D_{k}':v for k,v in directions.items()},
         **{f'summary_{k}':v for k,v in summaries.items()},
         scores=np.stack([r[3] for r in records]))
