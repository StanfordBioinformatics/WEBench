# WHY: Analyze matrix products and singular directions of supplied weights only, without applying a network to any input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[np.array([0,1,3,4]),np.array([2,7,8,10]),np.array([5,6,9,11])]
for j in [-1,0,1,2,3,4,6,7,9]:
    B1=A1 if j<0 else A1+D1[j]
    B2=A2 if j<0 else A2+D2[j]
    P=B2[:,:128]@B1[:,:128]
    print("\n",j,"linear weight-product row means",P.mean(axis=1))
    print("  product row norm",np.linalg.norm(P,axis=1))
    print("  within-group product-mean ranges",[np.ptp(P.mean(axis=1)[g]) for g in groups])
    print("  fc1 overall weight mean",B1[:,:128].mean(),
          "positive row means",np.sum(B1[:,:128].mean(axis=1)>0))
for j in [0,1,2,3,4,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:128].mean()>0: u[:,0]*=-1;v[0]*=-1
    inds=np.argsort(abs(u[:,0]))[-12:][::-1]
    print("\n",j,"leading left entries",list(zip(inds,np.round(u[inds,0],4))))
    print("source row means at these positions",A1[inds,:128].mean(axis=1))
    print("source output weights at largest entries:\n",A2[:,inds[:4]])
    print("source output-weight projection on leading left direction",A2[:,:128]@u[:,0])
    print("repaired output-weight projection on leading left direction",(A2+D2[j])[:,:128]@u[:,0])
