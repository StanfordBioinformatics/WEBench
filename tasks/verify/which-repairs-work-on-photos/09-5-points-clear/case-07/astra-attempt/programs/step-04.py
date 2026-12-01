# WHY: Compare low-rank weight directions and algebraic relationships among edits; no inputs or activations are used.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
ranks=[0,1,3,4,5,6,7,9]
uv={}
for j in ranks:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    uv[j]=(u[:,0],v[0])
    av=A1@v[0]
    print(j,"top-D1 cos(-A1v,u)",-av@u[:,0]/np.linalg.norm(av),
          "sv / norm(A1v)",s[0]/np.linalg.norm(av),
          "fc1 row-mean norm",np.linalg.norm((A1+D1[j])[:,:128].mean(axis=1)),
          "fc1 bias norm",np.linalg.norm((A1+D1[j])[:,-1]))
print("D1 top left cosines")
print(np.array([[abs(uv[j][0]@uv[k][0]) for k in ranks] for j in ranks]))
print("D1 top right cosines")
print(np.array([[abs(uv[j][1]@uv[k][1]) for k in ranks] for j in ranks]))
for j,k in [(1,6),(4,6),(7,4),(3,5),(2,8),(0,9)]:
    print("PAIR",j,k)
    for label,D in [("D1",D1),("D2",D2)]:
        t=np.sum(D[j]*D[k])/np.sum(D[k]**2)
        print(label,"scale",t,"residual",np.linalg.norm(D[j]-t*D[k]))
    print("D2 per-row scale:", np.sum(D2[j]*D2[k],axis=1)/np.sum(D2[k]**2,axis=1))
    print("D2 per-row residual:",np.linalg.norm(D2[j]-(np.sum(D2[j]*D2[k],axis=1)/np.sum(D2[k]**2,axis=1))[:,None]*D2[k],axis=1))
print("fc1 row-mean norm source",np.linalg.norm(A1[:,:128].mean(axis=1)))
# Algebraic regressions onto supplied weight tensors, not behavioral data.
G=[np.array([0,1,3,4]),np.array([2,7,8,10]),np.array([5,6,9,11])]
for j in [0,1,2,3,4,6,7,9]:
    B=A2+D2[j]
    print("\nCandidate",j,"within-group contrast norms",
          [np.linalg.norm(B[g]-B[g].mean(axis=0)) for g in G])
    print("group row-mean std", [np.std(B[g,:128].mean(axis=1)) for g in G])
    # projection onto the subspace spanned by original output rows and the constant and bias weight directions
    T=np.vstack([A2,np.r_[np.ones(128),0],np.r_[np.zeros(128),1]])
    C=np.linalg.lstsq(T.T,D2[j].T,rcond=None)[0].T
    print("D2 unexplained by source rows + constant/bias",np.linalg.norm(D2[j]-C@T))
    if j in [0,9]:
        print("source-row coefficients:\n",C[:,:12])
        print("constant and bias coefficients:\n",C[:,12:])
