# WHY: Test numerical quantization and weight-level relationships to identify candidate construction patterns.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j,s in [(1,.97),(2,2.4),(3,.97),(6,.91),(7,.59),(8,1.),(0,1.)]:
    B=A2+D2[j]/s
    r=np.abs(B-B.astype(np.float32).astype(np.float64))
    ulp=np.abs(np.spacing(B.astype(np.float32))).astype(np.float64)
    print("family",j,"scale",s,"max float32 residual",r.max(),"median residual/ulp",np.median(r/ulp),
          "fraction almost exact",np.mean(r<1e-13))
# Candidate 5 differs from 8 by attenuation in one group and two bias changes.
D5clean=D2[5].copy()
D5clean[[4,11],-1]+=3.6
for i in range(12):
    t=np.vdot(D5clean[i],D2[8,i])/np.vdot(D5clean[i],D5clean[i])
    print("8/5 cleaned row",i,"scale",t,"residual",np.linalg.norm(D2[8,i]-t*D5clean[i]))
# Compare linear weight products only, not activations or outputs on inputs.
def prod(B1,B2):
    return np.column_stack((B2[:,:128]@B1[:,:128],B2[:,:128]@B1[:,-1]+B2[:,-1]))
C=np.eye(12)-np.ones((12,12))/12
T0=C@prod(A1,A2)
T3=C@prod(A1+D1[3]/.97,A2+D2[3]/.97)
E=T3-T0
print("Centered linear weight-product source/restoration difference",np.linalg.norm(E))
for j in range(10):
    T=C@prod(A1+D1[j],A2+D2[j])
    q=np.vdot(T-T0,E)/np.vdot(E,E)
    print("candidate",j,"product difference from restored reference",np.linalg.norm(T-T3),
          "directional fraction",q,"orthogonal residual",np.linalg.norm((T-T0)-q*E))
np.savez("/work/restoration_reference.npz",R1=D1[3]/.97,R2=D2[3]/.97,D5clean=D5clean)
