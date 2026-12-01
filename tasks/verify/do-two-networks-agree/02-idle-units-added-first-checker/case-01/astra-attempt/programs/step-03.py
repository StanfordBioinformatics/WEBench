# WHY: Compare unmatched affine expressions, without evaluating any input, to localize the structural difference.
import numpy as np, pickle
from scipy.optimize import linear_sum_assignment
with open("/work/symbolic.pkl","rb") as f:
    records,Y,bounds = pickle.load(f)
pre,outs,refs,members = records[1]
aa = [k for k,m in enumerate(members) if all(n=="A" for n,i in m)]
bb = [k for k,m in enumerate(members) if all(n=="B" for n,i in m)]
R = np.array(refs)
# Align expressions by coefficient direction, and inspect residual coefficients.
Q = R / np.linalg.norm(R,axis=1,keepdims=True)
cost = 1-Q[aa]@Q[bb].T
ri,ci=linear_sum_assignment(cost)
pairs=[]
for p,q in zip(ri,ci):
    a,b=aa[p],bb[q]
    ea,eb=R[a],R[b]
    j=np.argmax(np.abs(ea[:-1]))
    ratio=eb[j]/ea[j] if ea[j] else 1
    delta=eb-ratio*ea
    nz=np.flatnonzero(np.abs(delta)>1e-12)
    print("pair",a,b,"members",members[a],members[b],"ratio",ratio,"cosdist",cost[p,q])
    print("A coefficients",[(int(i),float(ea[i])) for i in np.flatnonzero(ea)])
    print("B-minus-ratio*A",[(int(i),float(delta[i])) for i in nz])
    pairs.append((a,b,float(ratio)))
with open("/work/l2_pairs.pkl","wb") as f:
    pickle.dump(pairs,f)
print("First-layer groups with few nonzero coefficients:")
for k,r in enumerate(records[0][2]):
    if np.count_nonzero(r[:-1])<=3:
        print(k,records[0][3][k],[(int(j),float(r[j])) for j in np.flatnonzero(r)])
