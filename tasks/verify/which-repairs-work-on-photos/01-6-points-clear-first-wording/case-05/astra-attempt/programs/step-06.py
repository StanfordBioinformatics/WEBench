# WHY: Compare repair subspaces and conserved output-weight directions without evaluating any network.
import numpy as np
from scipy.linalg import subspace_angles
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [0,1,2,4,5,6,7]:
    print("j",j,"D2 singulars",np.linalg.svd(D2[j],compute_uv=False))
    print("D2 sum rows norm",np.linalg.norm(D2[j].sum(axis=0)),"D1 unchanged rows",np.flatnonzero(np.linalg.norm(D1[j],axis=1)<1e-12))
for i,j in [(0,7),(0,4),(7,4)]:
    for layer,D in [(1,D1),(2,D2)]:
        ui,si,vi=np.linalg.svd(D[i],full_matrices=False)
        uj,sj,vj=np.linalg.svd(D[j],full_matrices=False)
        for r in [2,4,12]:
            print("pair",i,j,"layer",layer,"r",r,
                  "left cos",np.linalg.svd(ui[:,:r].T@uj[:,:r],compute_uv=False),
                  "right cos",np.linalg.svd(vi[:r]@vj[:r].T,compute_uv=False))
# Projection of first-layer edit columns into source output-row span.
for j in [0,4,7]:
    mask=np.linalg.norm(D1[j],axis=1)>1e-12
    C=B[:,:128].T.copy(); C[~mask]=0
    Q=np.linalg.svd(C,full_matrices=False)[0]
    residual=D1[j]-Q@(Q.T@D1[j])
    print("D1",j,"relative residual outside masked B.T span",np.linalg.norm(residual)/np.linalg.norm(D1[j]))
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print("D2 top right sign fractions",np.mean(v[:4,:128]>0,axis=1))
    print("D2 top right means",v[:4,:128].mean(axis=1))
    print("D2 top left class coefficients\n",u[:,:4]*s[:4])
