# WHY: Test numerical provenance of the reconstructed reference using only weight precision and affine relationships.
import numpy as np
z=np.load("/work/heads.npz"); r=np.load("/work/reference.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1,R2=r["R1"],r["R2"]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
def stats(M):
    F=M.astype(np.float32).astype(np.float64)
    err=np.abs(M-F)
    spacing=np.abs(np.spacing(M.astype(np.float32)).astype(np.float64))
    print("max abs float32 residual",err.max(),"median relative ULP",np.median(err/spacing),
          "fraction within 1e-12",np.mean(err<1e-12))
print("source fc2");stats(B)
print("reference fc2");stats(R2)
for j in [1,4,6,7,8,9]:
    print("candidate",j,"fc2");stats(B+D2[j])
# Test stated scalar strengths for an underlying float32 reference.
T=R2-B
print("\nAffine-strength float32 residuals:")
for strength in [.25,.5,.65,.75,.8,.85,.9,.95,1.,1.05,1.1,1.2,1.25,1.3,1.5,1.8,1.95,2.,2.4]:
    C=B+T/strength
    F=C.astype(np.float32).astype(np.float64)
    e=np.abs(C-F)
    print(strength,"median ULP",np.median(e/np.abs(np.spacing(C.astype(np.float32)))),"fraction abs<1e-12",np.mean(e<1e-12))
# Direct weight-product comparison along the common direction of the rank-one edit.
_,_,vt=np.linalg.svd(D1[1],full_matrices=False)
v=vt[0]
if v[:128].sum()<0:v=-v
def product(P,Q):return Q[:,:128]@P
P0=product(A,B);Pr=product(R1,R2)
t=np.full(12,-1/3);t[[2,3,8]]=1;t/=np.linalg.norm(t)
print("\nCommon weight-mode anchor product, source/reference",t@P0@v,t@Pr@v)
for j in range(10):
    P=product(A+D1[j],B+D2[j])
    print(j,"anchor-mode product",t@P@v,"distance to reference on mode",np.linalg.norm((P-Pr)@v))
