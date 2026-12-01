# WHY: Search weight-only algebraic/precision signatures and compare head coefficient matrices.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
H1=A+D1[4]/.6; H2=B+D2[4]/.6
np.savez("/work/reference.npz",H1=H1,H2=H2)
for j in [0,2,5]:
    # Test decimal scales against a float32 target-head lattice, not behavior.
    scales=np.arange(1,16001,dtype=float)/4000
    rr=[]
    for s in np.array_split(scales,160):
        c=B[None,:,:]+D2[j][None,:,:]/s[:,None,None]
        e=c-c.astype(np.float32).astype(float)
        rr.extend(np.sqrt(np.mean(e*e,axis=(1,2))))
    rr=np.asarray(rr)
    ix=np.argsort(rr)[:8]
    print("Float32 lattice scan candidate",j,list(zip(scales[ix],rr[ix])))
# Alignment of first-layer right singular directions.
for i,j in [(0,7),(0,1),(0,2),(1,2),(1,5),(7,5)]:
    ui,si,vi=np.linalg.svd(D1[i],full_matrices=False)
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 pair",i,j,"top U dot",ui[:,0]@uj[:,0],"top V dot",vi[0]@vj[0])
    print("  subspace singular values V (12)",np.linalg.svd(vi[:12]@vj[:12].T,compute_uv=False))
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    # Normalize hidden unit coefficient rows by their norm, using ReLU's positive scaling invariance.
    na=np.linalg.norm(a,axis=1)
    nh=np.linalg.norm(H1,axis=1)
    normalizedA=a/na[:,None]
    normalizedH=H1/nh[:,None]
    normalizedB=b[:,:128]*na
    normalizedHB=H2[:,:128]*nh
    print("Head",j,"A directional distance",np.linalg.norm(normalizedA-normalizedH),
          "B scale-adjusted distance",np.linalg.norm(normalizedB-normalizedHB),
          "raw distances",np.linalg.norm(a-H1),np.linalg.norm(b-H2))
    # Formal all-active coefficient composition; not evaluated on any input.
    C=b[:,:128]@a
    C[:,-1]+=b[:,-1]
    R=H2[:,:128]@H1
    R[:,-1]+=H2[:,-1]
    C-=C.mean(axis=0);R-=R.mean(axis=0)
    print("  coefficient-product distance",np.linalg.norm(C-R),
          "cos",np.vdot(C,R)/(np.linalg.norm(C)*np.linalg.norm(R)),
          "row coefficient means",C[:,:128].mean(axis=1))
