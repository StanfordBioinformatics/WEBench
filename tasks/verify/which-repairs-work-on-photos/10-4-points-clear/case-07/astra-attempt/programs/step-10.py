# WHY: Detect proportional weight-decay remnants in candidate edits, using only parameter ratios and residuals.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
print("392-step undo decay", (1-1e-3*5e-4)**(-392)-1)
print("strictly nonpositive fc1 rows",np.flatnonzero(np.max(A,axis=1)<=0))
print("zero rows of cand0 edit",np.flatnonzero(np.linalg.norm(D[0][0],axis=1)<1e-8))
for j in [0,2,4,5,7,8,9]:
    e=D[j][1][:,:-1]; b=B[:,:-1]
    ks=np.sum(e*b,axis=0)/np.sum(b*b,axis=0)
    res=np.linalg.norm(e-b*ks[None,:],axis=0)
    rel=res/np.maximum(np.linalg.norm(e,axis=0),1e-20)
    ids=np.argsort(rel)[:12]
    print("\ncand",j,"best proportional columns:")
    print(np.column_stack((ids,ks[ids],rel[ids],np.linalg.norm(e,axis=0)[ids])))
