# WHY: Identify weight-only projection, centering, and low-rank rollback mechanisms.
import numpy as np
Z=np.load("/work/heads.npz")
A1=Z["A1"]; A2=Z["A2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U,s,Vt=np.linalg.svd(A1,full_matrices=False)
print("source fc1 leading singular values",s[:15])
print("source fc2 singular values",np.linalg.svd(A2,compute_uv=False))
for j in (0,3,4,5,7,9):
    D=Z[f"D1_{j}"]; u,sd,v=np.linalg.svd(D,full_matrices=False)
    print("\nCAND",j,"fc1")
    for q in range(min(2,(sd>1e-7).sum())):
        a=u[:,q]*sd[q]; b=v[q]
        if b[:-1].mean()<0: a=-a; b=-b
        av=A1@b
        m=A1[:,:-1].mean(1)
        print("component",q,"strength",sd[q],"right mean/std/bias",b[:-1].mean(),b[:-1].std(),b[-1])
        print("left align -A1*v",np.dot(a,-av)/np.linalg.norm(a)/np.linalg.norm(av),
              "left align -rowmean",np.dot(a,-m)/np.linalg.norm(a)/np.linalg.norm(m))
        print("right squared projections onto source top singular vectors", (Vt[:10]@b)**2)
        if q==0 and j in (0,4):
            print("right vector",b)
            print("left vector",a)
for j in range(10):
    D=Z[f"D2_{j}"]
    # Fit D = L A2, a comparison between weight tensors (not behaviors).
    L=D@np.linalg.pinv(A2)
    R=D-L@A2
    print("cand",j,"fc2 row span residual",np.linalg.norm(R), "fraction",np.linalg.norm(R)/np.linalg.norm(D))
    if j in (0,3,4,6,7,8):
        print("left row mixing")
        print(L)
print("M",W["mislabel_matrix"])
