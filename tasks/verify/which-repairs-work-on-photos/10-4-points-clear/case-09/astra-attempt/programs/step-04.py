# WHY: Recover exact weight-level mixing and quantify distances to a reference head, without inputs or activations.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
R2=D2[9]/2.275
T=B+R2
M=(B+D2[8])@np.linalg.pinv(T)
print("C8 output-row mixing of common repaired head; residual",np.linalg.norm((B+D2[8])-M@T))
print(M)
# Hypothesized bias damage magnitudes are examined as weight decompositions only.
C0=D2[0].copy(); C0[[0,2,3,9],-1]+=1.55
C5=D2[5].copy(); C5[3,-1]-=2.1
C1=D2[1].copy(); C1[10,-1]-=4.65
C3=D2[3].copy(); C3[[2,6,10],-1]+=1.5
print("C1 / C3 common baseline difference",np.linalg.norm(C1-C3))
print("C0 bias-adjusted update sv",np.linalg.svd(C0,compute_uv=False))
print("C5 bias-adjusted update sv",np.linalg.svd(C5,compute_uv=False))
print("C1 bias-adjusted update sv",np.linalg.svd(C1,compute_uv=False))
for dname,d in [("D1_5",D1[5]),("D2_5_bias_adjusted",C5)]:
    e=D1[6] if dname=="D1_5" else D2[6]
    c=np.vdot(e,d)/np.vdot(d,d)
    r=e-c*d
    print("C6 vs",dname,"scale",c,"residual norm",np.linalg.norm(r),
          "entry sd",np.std(r),"maxabs",np.max(np.abs(r)),
          "resid alignment source",np.vdot(r,A if dname=="D1_5" else B))
# Compare head geometries. Removing a common fc2 row vector leaves all pairwise class contrasts unchanged.
Ar=A+D1[5]; Br=B+C5
def centerrows(X): return X-X.mean(axis=0,keepdims=True)
Br0=centerrows(Br)
P=Br[:,:-1]@Ar
Pr=centerrows(P)
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    a_cos=(a*Ar).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(Ar,axis=1)
    b0=centerrows(b)
    bp=centerrows(b[:,:-1]@a)
    print("C",j,"A row cos mean/min",a_cos.mean(),a_cos.min(),
          "A distance",np.linalg.norm(a-Ar),
          "B contrast distance",np.linalg.norm(b0-Br0),
          "B weights contrast distance",np.linalg.norm(b0[:,:-1]-Br0[:,:-1]),
          "two-weight product cos",np.vdot(bp,Pr)/np.linalg.norm(bp)/np.linalg.norm(Pr))
print("\nReference norms",np.linalg.norm(Ar),np.linalg.norm(Br),np.linalg.norm(Br0))
print("reference pairwise row norms",[np.linalg.norm(Br[i]-Br[k]) for i,k in [(0,1),(2,4),(5,7)]])
np.savez("/work/reference_components.npz", R0_2=C0,Rcenter_2=C1,R5_2=C5,Rcommon_2=R2,Ar=Ar,Br=Br,M8=M)
