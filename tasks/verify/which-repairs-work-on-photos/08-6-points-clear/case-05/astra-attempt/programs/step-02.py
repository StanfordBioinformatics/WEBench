# WHY: Compare candidate weight edits and their matrix structure; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
z=np.load('/work/head_analysis.npz')
A,B,D1,D2=[z[k] for k in ['A','B','D1','D2']]
for ds,name in [(D1,'First-layer edits'),(D2,'Second-layer edits')]:
    X=ds.reshape(10,-1)
    n=np.linalg.norm(X,axis=1)
    print(name)
    print("Cosines:\n",(X@X.T)/np.outer(n,n))
    print("Pairwise distances:\n",np.sqrt(np.maximum(0,n[:,None]**2+n[None,:]**2-2*X@X.T)))
    print("Singular values per edit:")
    for j in range(10):
        print(j,np.linalg.svd(ds[j],compute_uv=False)[:15])
print("Final-layer row means (weights only):")
print("src",B[:,:-1].mean(axis=1))
for j in range(10):
    C=B+D2[j]
    print(j,"mean",C[:,:-1].mean(axis=1),"norm",np.linalg.norm(C[:,:-1],axis=1))
print("Group mislabel matrix:\n",W['mislabel_matrix'])
print("First-layer row/bias summaries")
for j,C in [(-1,A)]+[(j,A+D1[j]) for j in range(10)]:
    print(j,"row means percentiles",np.percentile(C[:,:-1].mean(axis=1),[0,10,25,50,75,90,100]),
          "bias percentiles",np.percentile(C[:,-1],[0,10,25,50,75,90,100]))
