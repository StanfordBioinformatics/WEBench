# WHY: Compare candidate edits algebraically; no network is evaluated.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("source output biases",B[:,-1])
for tag,D in [("fc1",DA),("fc2",DB)]:
    flat=D.reshape(10,-1); norms=np.linalg.norm(flat,axis=1)
    print(tag,"cosines\n",(flat@flat.T)/np.outer(norms,norms))
    print(tag,"singular values")
    for j in range(10):
        print(j,np.linalg.svd(D[j],compute_uv=False)[:14])
print("Repaired output row norms, row means, correlations with original")
for j in range(10):
    C=B+DB[j]
    print(j,"norm",np.linalg.norm(C[:,:-1],axis=1),
          "mean",C[:,:-1].mean(axis=1),
          "corr",np.sum(C[:,:-1]*B[:,:-1],axis=1)/(np.linalg.norm(C[:,:-1],axis=1)*np.linalg.norm(B[:,:-1],axis=1)))
print("Pairwise edit differences")
for i in range(10):
    for j in range(i):
        if np.linalg.norm(DA[i]-DA[j])<1e-5 or abs(np.sum(DA[i]*DA[j])/(np.linalg.norm(DA[i])*np.linalg.norm(DA[j])))>0.99:
            s=np.sum(DA[i]*DA[j])/np.sum(DA[j]**2)
            print(i,j,"fc1 scale",s,"resid",np.linalg.norm(DA[i]-s*DA[j]),"fc2 difference",np.linalg.norm(DB[i]-DB[j]))
