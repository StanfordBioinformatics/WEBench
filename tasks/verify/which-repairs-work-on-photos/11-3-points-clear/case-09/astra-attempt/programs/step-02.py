# WHY: Compare candidate edits, singular values, and bias-only changes using weights alone.
import numpy as np
d=np.load("/work/head_geometry.npz")
A,B,D1,D2=(d[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("mislabel matrix\n",W["mislabel_matrix"])
for name,D in [("D1",D1),("D2",D2),("D2 without bias",D2[:,:,:-1])]:
    F=D.reshape(10,-1)
    N=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",(F@F.T)/(N[:,None]*N[None,:]))
print("pairwise D1 distances\n",np.linalg.norm(D1[:,None]-D1[None,:],axis=(2,3)))
for j in range(10):
    print("\nCAND",j)
    print("D1 singular",np.linalg.svd(D1[j],compute_uv=False)[:13])
    print("D2 singular",np.linalg.svd(D2[j],compute_uv=False))
    print("D1 bias norm/range", np.linalg.norm(D1[j,:,-1]),D1[j,:,-1].min(),D1[j,:,-1].max())
    print("D2 row norms", np.linalg.norm(D2[j,:,:-1],axis=1))
    print("repaired fc2 row norms",np.linalg.norm((B+D2[j])[:,:-1],axis=1))
print("\nD2 0->3 difference sv",np.linalg.svd(D2[3]-D2[0],compute_uv=False))
print("D2 1->9 difference sv",np.linalg.svd(D2[9]-D2[1],compute_uv=False))
print("D2 1->9 nonbias difference",np.linalg.norm((D2[9]-D2[1])[:,:-1]))
