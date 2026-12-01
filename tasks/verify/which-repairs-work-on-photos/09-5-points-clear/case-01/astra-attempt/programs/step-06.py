# WHY: Compare candidate correction geometry with a shared broad-update reference using weight products only.
import numpy as np
Z=np.load("/work/heads.npz"); A,B=Z["A"],Z["B"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Dref=Z["D1_5"]
u3,s3,v3=np.linalg.svd(Z["D1_3"],full_matrices=False)
m=v3[0]/v3[0,-1]
q=m/np.linalg.norm(m)
print("weight-derived direction norm",np.linalg.norm(m))
print("reference correction norm along direction",np.linalg.norm(Dref@q))
for j in range(10):
    D=Z[f"D1_{j}"]
    a=D@q; b=Dref@q
    print(j,"direction correction norm",np.linalg.norm(a),
          "alignment with reference",a@b/(np.linalg.norm(a)*np.linalg.norm(b)),
          "reference scale",a@b/(b@b),
          "residual",np.linalg.norm(a-b))
print("D1 reference difference spectra")
for j,scale in [(7,1.),(4,1/1.65),(8,1.),(1,1.)]:
    R=scale*Z[f"D1_{j}"]-Dref
    print(j,"norm",np.linalg.norm(R),"svals",np.linalg.svd(R,compute_uv=False)[:24])
# Compare compositions of affine weight tensors, without applying activations or evaluating any inputs.
Cref=(B+1.25*Z["D2_5"])[:,:128]@(A+Dref)
Cref[:,-1]+=(B+1.25*Z["D2_5"])[:,-1]
Cref-=Cref.mean(axis=0)
for j in [-1]+list(range(10)):
    H1=A if j<0 else A+Z[f"D1_{j}"]
    H2=B if j<0 else B+Z[f"D2_{j}"]
    C=H2[:,:128]@H1
    C[:,-1]+=H2[:,-1]
    C-=C.mean(axis=0)
    print("composition",j,"distance",np.linalg.norm(C-Cref),
          "cosine",np.sum(C*Cref)/(np.linalg.norm(C)*np.linalg.norm(Cref)))
# Per-group residual after removing group-common weight shifts.
for j in range(10):
    T=B+Z[f"D2_{j}"]
    R=B+1.25*Z["D2_5"]
    print("D2 comparison",j,[(np.linalg.norm((T[g]-T[g].mean(axis=0))-(R[g]-R[g].mean(axis=0))))
                            for g in [[0,1,4,5],[2,3,8,10],[6,7,9,11]]])
