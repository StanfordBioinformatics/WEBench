# WHY: Compare candidates to a float32-consistent reference reconstructed from candidate 7.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
Ar=A+DA[7]/1.5
Br=B+DB[7]/1.5
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def product(C,D):
    P=D[:,:128]@C
    P[:,-1]+=D[:,-1]
    return P
Pr=product(Ar,Br)
print("reference norms",np.linalg.norm(Ar),np.linalg.norm(Br))
print("reference output means",Br[:,:128].mean(axis=1))
print("reference output biases",Br[:,-1])
for j in range(10):
    C=A+DA[j]; D=B+DB[j]
    P=product(C,D)
    cos=np.sum(C*Ar,axis=1)/(np.linalg.norm(C,axis=1)*np.linalg.norm(Ar,axis=1))
    print(j,"reference distances",np.linalg.norm(C-Ar),np.linalg.norm(D-Br),np.linalg.norm(P-Pr),
          "fc1 row-cos quantiles",np.quantile(cos,[0,.1,.5,.9,1]))
# These are coordinate averages of weight products, not network outputs.
print("Affine-product weight row means:")
for j in [-2,-1]+list(range(10)):
    C,D=(Ar,Br) if j==-2 else ((A,B) if j==-1 else (A+DA[j],B+DB[j]))
    print(j,product(C,D)[:,:128].mean(axis=1))
np.savez("/work/reference_head.npz",A=Ar,B=Br)
