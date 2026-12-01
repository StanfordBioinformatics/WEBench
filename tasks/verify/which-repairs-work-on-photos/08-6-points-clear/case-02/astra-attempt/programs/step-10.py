# WHY: Test exact affine relationships among supplied weight matrices and the float32 checkpoint inferred from quantization.
import numpy as np
np.set_printoptions(precision=8,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
H2=B+D2[6]/.875
H1=A+D1[6]/.875
print("checkpoint output bias",H2[:,-1])
print("checkpoint norm",np.linalg.norm(H2))
P=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    C=B+D2[j]
    for center in [False,True]:
        Q=P if center else np.eye(12)
        mats=[Q@H2,Q@B]
        X=np.stack([m.ravel() for m in mats],axis=1)
        co=np.linalg.lstsq(X,(Q@C).ravel(),rcond=None)[0]
        res=np.linalg.norm((Q@C).ravel()-X@co)
        print(j,"center",center,"coefficients H/source",co,"residual",res)
print("8 checkpoint class-row transform")
L=(B+D2[8])@np.linalg.pinv(H2)
print("residual",np.linalg.norm(B+D2[8]-L@H2))
print(L)
# Check whether first-layer directions can be explained by scaling an inferred checkpoint.
for j in [1,8]:
    best=[]
    for gain in np.linspace(.5,2,301):
        M=gain*H1-A
        u,s,v=np.linalg.svd(M,full_matrices=False)
        Mr=(u[:,:12]*s[:12])@v[:12]
        c=np.vdot(Mr,D1[j])/np.vdot(Mr,Mr)
        best.append((np.linalg.norm(D1[j]-c*Mr),gain,c))
    print("D1",j,"best scaled checkpoint approximations",sorted(best)[:5])
np.savez("/work/checkpoint_inference.npz",H1_approx=H1,H2=H2)
