# WHY: Compute an analytic angular kernel between first-layer weight rows, then contract it with second-layer weights to compare head geometry without point evaluations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/head_reference.npz")
H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def kernel(X,Y):
    nx=np.linalg.norm(X,axis=1)
    ny=np.linalg.norm(Y,axis=1)
    den=np.outer(nx,ny)
    z=np.clip(X@Y.T/np.maximum(den,1e-100),-1,1)
    theta=np.arccos(z)
    return den*(np.sin(theta)+(np.pi-theta)*z)/(2*np.pi)
# The feature metric is derived only from the reference edit's leading right singular vector.
u,s,v=np.linalg.svd(D1[4],full_matrices=False)
direction=v[0].copy()
for stretch in [1.,3.,10.]:
    M=np.eye(129)+(stretch-1)*np.outer(direction,direction)
    X=H1@M
    Q=C@H2[:,:128]
    Kxx=kernel(X,X)
    ref_norm=np.trace(Q@Kxx@Q.T)
    print("\nmetric stretch",stretch,"reference kernel norm",np.sqrt(ref_norm))
    for j in [-1]+list(range(10)):
        B1=A1 if j<0 else A1+D1[j]
        B2=A2 if j<0 else A2+D2[j]
        Y=B1@M;P=C@B2[:,:128]
        selfnorm=np.trace(P@kernel(Y,Y)@P.T)
        cross=np.trace(P@kernel(Y,X)@Q.T)
        relative=np.sqrt(max(0,selfnorm+ref_norm-2*cross)/ref_norm)
        align=cross/np.sqrt(selfnorm*ref_norm)
        print(j,"relative kernel distance",round(relative,4),"alignment",round(align,4))
print("\nReference energy-direction class coefficients")
for name,F in [("all",H1[:,:128]),("positive",np.maximum(H1[:,:128],0))]:
    d=np.linalg.norm(F,axis=1);d/=np.linalg.norm(d)
    q=C@H2[:,:128]@d
    print(name,q)
