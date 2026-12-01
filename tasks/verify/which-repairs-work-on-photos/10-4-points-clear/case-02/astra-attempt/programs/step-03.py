# WHY: Compare candidate weight edits, singular spectra, and source class-row structure.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/np.outer(norms,norms))
    print(name,"distances\n",np.linalg.norm(F[:,None,:]-F[None,:,:],axis=-1))
    for j,d in enumerate(D):
        print(name,j,"singular",np.linalg.svd(d,compute_uv=False)[:13],
              "bias norm",np.linalg.norm(d[:,-1]))
print("source bias1 range",np.min(A1[:,-1]),np.max(A1[:,-1]))
print("source bias2",A2[:,-1])
print("source fc2 row norms",np.linalg.norm(A2,axis=1))
print("source fc2 row means",A2.mean(axis=1))
print("mislabel matrix\n",W["mislabel_matrix"])
for j in range(10):
    B1,B2=A1+D1[j],A2+D2[j]
    print("cand",j,"fc2 norms",np.linalg.norm(B2,axis=1))
    print("cand",j,"fc2 means",B2.mean(axis=1))
    print("cand",j,"fc1 bias range",B1[:,-1].min(),B1[:,-1].max())
