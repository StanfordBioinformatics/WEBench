# WHY: Complete algebraic row-space and scaling comparisons after fixing the NumPy alias.
import numpy as np
from fractions import Fraction
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j in [0,2,3,4,5,6,7,9]:
    D=D2[j][:,:-1]; F=B[:,:-1]
    L=D@np.linalg.pinv(F)
    Fplus=np.vstack([F,np.ones(128)])
    Lplus=D@np.linalg.pinv(Fplus)
    print("\nfc2",j,"row-space residual fractions:",np.linalg.norm(D-L@F)/np.linalg.norm(D),
          np.linalg.norm(D-Lplus@Fplus)/np.linalg.norm(D))
    if j in [4,6,9]:
        print("L:\n",L)
print("\nscaling ratios for related edits")
for label,Ds,pairs in [("D1",D1,[(0,1),(2,7),(4,5),(4,6)]),
                      ("D2",D2[:,:,:-1],[(0,1),(2,7),(4,5),(6,8)])]:
    for i,j in pairs:
        scale=np.vdot(Ds[i],Ds[j])/np.vdot(Ds[i],Ds[i])
        print(label,i,j,"scale",scale,Fraction(float(scale)).limit_denominator(10000),"residual",np.linalg.norm(Ds[j]-scale*Ds[i]))
        if label=="D2":
            scales=np.sum(Ds[i]*Ds[j],axis=1)/np.sum(Ds[i]**2,axis=1)
            print("row scales",scales,"fractions",[str(Fraction(float(x)).limit_denominator(10000)) for x in scales],
                  "row residual",np.linalg.norm(Ds[j]-scales[:,None]*Ds[i],axis=1))
# Compare low-rank edit subspaces, regardless of arbitrary factorization rotations.
print("\nfc1 source projection residuals")
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    r=np.sum(s>s[0]*1e-8)
    P=v[:r].T@v[:r]
    sleft=np.linalg.norm(D1[j]+A@P)/np.linalg.norm(D1[j])
    print(j,"rank",r,"fraction edit aligned with negative source projection",
          -np.sum(D1[j]*(A@P))/np.sum(D1[j]**2),"projection residual",sleft)
