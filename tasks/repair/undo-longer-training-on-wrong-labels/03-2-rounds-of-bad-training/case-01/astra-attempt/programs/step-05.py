# WHY: Examine cross-layer weight products and contrast energies; these are parameter-space calculations, not network evaluations.
import numpy as np
from scipy.stats import linregress
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; B=w['fc2_w']
missing=[1,2,5,6,7,10]; sinks=[0,11]; unaffected=[3,4,8,9]
qs=np.linspace(.05,.95,19)
ref=np.quantile(B[unaffected].ravel(),qs)
R=B.copy()
for ids in [missing,sinks]:
    fit=linregress(np.quantile(B[ids].ravel(),qs),ref)
    R[ids]=fit.slope*B[ids]+fit.intercept
C0=np.c_[B[0]-B[[5,7,10]].mean(0),B[11]-B[[1,2,6]].mean(0)]
Cr=np.c_[R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)]
Cm=(C0+Cr)/2
coef=np.linalg.lstsq(np.c_[np.ones(128),Cm],A.mean(1),rcond=None)[0]
Ar=A-(Cm@coef[1:])[:,None]
print("Output affine model: corrected means/std")
print(np.c_[R.mean(1),R.std(1)])
print("midpoint contrast mean",Cm.mean(0),"fc1 regression coef",coef)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("pair: Bcontrast norm, contrast*A norm, amplification; before and parameter-corrected")
pairs=[(0,5),(0,7),(0,10),(5,7),(5,10),(7,10),
       (11,1),(11,2),(11,6),(1,2),(1,6),(2,6),
       (3,4),(3,8),(3,9),(4,8),(4,9),(8,9)]
for i,j in pairs:
    vals=[]
    for AA,BB in [(A,B),(Ar,R),(Ar-Ar.mean(1)[:,None],R)]:
        c=BB[i]-BB[j]; pn=np.linalg.norm(c@AA)
        vals.extend([np.linalg.norm(c),pn,pn/np.linalg.norm(c)])
    print((i,j),np.round(vals,4))
print("within-group weight-space orthonormal directions and A amplification eigenvalues")
for ids in [[0,5,7,10],[11,1,2,6],[3,4,8,9]]:
    X=R[ids]-R[ids].mean(0)
    _,s,V=np.linalg.svd(X,full_matrices=False)
    Q=V[:3]
    print(ids,'B singulars',s[:3], 'A amplification',np.linalg.svd(Q@Ar,compute_uv=False),
          'Acentered amplification',np.linalg.svd(Q@(Ar-Ar.mean(1)[:,None]),compute_uv=False))
print("Projection on all centered output directions")
_,s,V=np.linalg.svd(R-R.mean(0),full_matrices=False)
Q=V[:11]
print("A amplification",np.linalg.svd(Q@Ar,compute_uv=False))
print("Fc1 singulars before after",np.linalg.svd(A,compute_uv=False)[:16],np.linalg.svd(Ar,compute_uv=False)[:16])
np.savez('/work/weight_model.npz',B_affine=R,A_mean_corrected=Ar,C_mid=Cm,coef=coef)
