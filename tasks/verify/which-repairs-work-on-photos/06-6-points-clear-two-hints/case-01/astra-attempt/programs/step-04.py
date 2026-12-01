# WHY: Check weight-only affine relationships and cross-candidate row alignment to distinguish repair strength from row corruption.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_edits.npz"); A=z["A"];B=z["B"]
D1=[z[f"D1_{j}"] for j in range(10)]
D2=[z[f"D2_{j}"] for j in range(10)]
np.set_printoptions(precision=5,suppress=True,linewidth=190)
# Remove the exactly observed group-specific attenuation in candidate 4.
groups=[np.array([0,1,4,5]),np.array([2,3,8,10]),np.array([6,7,9,11])]
for head,base,X,Y in [("fc1",A,D1[4],D1[6]),("fc2",B,D2[5],D2[6]),
                      ("fc2 family 0 vs 7",B,D2[0],D2[7])]:
    for biases in [False,True]:
        sl=slice(None) if biases else slice(0,128)
        mats=[X[:,sl],base[:,sl],np.ones_like(base[:,sl])]
        coef=np.linalg.lstsq(np.column_stack([M.ravel() for M in mats]),Y[:,sl].ravel(),rcond=None)[0]
        res=Y[:,sl]-sum(c*M for c,M in zip(coef,mats))
        print(head,"include biases",biases,"coefficients [other edit, source, constant]:",coef,
              "relative residual",np.linalg.norm(res)/np.linalg.norm(Y[:,sl]))
for i,j in [(4,6),(5,6),(0,6),(2,6),(7,6),(4,5),(0,7)]:
    X=(B+D2[i])[:,:128];X=X-X.mean(1)[:,None]
    Y=(B+D2[j])[:,:128];Y=Y-Y.mean(1)[:,None]
    cos=X@Y.T/(np.linalg.norm(X,axis=1)[:,None]*np.linalg.norm(Y,axis=1)[None,:])
    rr,cc=linear_sum_assignment(-cos)
    print("\nFinal fc2 rows",i,"matched to",j,":",cc)
    print("own",np.diag(cos),"matched",cos[rr,cc])
    if (i,j)==(5,6):
        print("cosine matrix:\n",cos)
# Mean-step vector comparisons, allowing source means and biases as additional explanatory vectors.
m=A[:,:128].mean(1)
for j in range(10):
    dm=D1[j][:,:128].mean(1)
    mat=np.column_stack([m,A[:,128],np.ones(128)])
    coef=np.linalg.lstsq(mat,dm,rcond=None)[0]
    print("candidate",j,"fc1 mean step fit [source mean, source bias, constant]:",coef,
          "residual",np.linalg.norm(dm-mat@coef))
# Per-group mean correction relative to source.
for j in range(10):
    print("candidate",j,"fc2 source-group mean contrasts and final-group mean contrasts:")
    for G in groups:
        m0=B[G,:128].mean(1)
        m1=(B+D2[j])[G,:128].mean(1)
        print(G.tolist(), "source",m0-m0.mean(),"final",m1-m1.mean())
