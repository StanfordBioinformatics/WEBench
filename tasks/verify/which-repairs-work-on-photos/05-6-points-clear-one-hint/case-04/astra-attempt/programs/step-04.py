# WHY: Measure class-contrast geometry using only matrix products and norms of supplied weights.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
groups=[[0,1,5,4],[2,7,9,11],[3,8,10,6]]
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    aw,bw=a[:,:-1],b[:,:-1]
    # Composition without a nonlinearity is used solely as a weight-geometry statistic.
    P=bw@aw
    print("\n",j,"composed row means",P.mean(1))
    print("composed row norms",np.linalg.norm(P,axis=1))
    stats=[]
    for g in groups:
        contrast=bw[g[-1]]-bw[g[:3]].mean(0)
        composed=contrast@aw
        stats.append([contrast.mean(),np.linalg.norm(contrast),composed.mean(),np.linalg.norm(composed)])
    print("sink-minus-others: mean, norm, composed mean, composed norm\n",np.array(stats))
print("\nBias/row-mean correlations of updates")
for j in range(10):
    print(j,[(np.corrcoef(d[:,:-1].mean(1),d[:,-1])[0,1] if np.linalg.norm(d[:,-1])>0 else None,
              np.linalg.norm(d[:,-1])/np.linalg.norm(d[:,:-1].mean(1)))
             for d in [D1[j],D2[j]]])
print("fc2 biases at undamaged scaled candidate3 references")
for s in [1.6,2.,2.4,2.6666666667,3.3333333333]:
    print(s, (B+s*D2[3])[:,-1], "row means", (B+s*D2[3])[:,:-1].mean(1))
