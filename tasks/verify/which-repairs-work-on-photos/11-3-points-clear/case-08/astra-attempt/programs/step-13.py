# WHY: Measure output-row means and group-centered weight statistics, without computing logits for any input.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=220)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
H=np.load("/work/structural_reference.npz")["H2"]
keep=[2,3,8]
missing=[0,1,4,5,6,7,9,10,11]
print("reference output row means",H[:,:128].mean(1))
for j in [-1]+list(range(10)):
    C=B if j==-1 else B+D2[j]
    m=C[:,:128].mean(1)
    print(j,"row means",m,
          "retained-minus-missing mean",m[keep].mean()-m[missing].mean())
# Anisotropic correction directions: projections of weight rows onto weight-derived subspaces.
for basisj in [0,2,4,5,8]:
    _,s,v=np.linalg.svd(D2[basisj,:,:128],full_matrices=False)
    q=v[0]
    if q.sum()<0:q=-q
    print("basis",basisj,"leading direction cosine with uniform",q.sum()/np.sqrt(128))
    print("reference centered projection",(H[:,:128]-H[:,:128].mean(0))@q)
    for j in [2,3,4,5,8]:
        C=B+D2[j]
        z=(C[:,:128]-C[:,:128].mean(0))@q
        print(j,"projection residual norm",np.linalg.norm(z-(H[:,:128]-H[:,:128].mean(0))@q))
