# WHY: Compare two weight-only models of first-layer damage: full directional removal versus a shared-column Adam-like shift.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
T=np.array([3,4,5]); S=np.array([0,1,2,6,7,8,9,10,11])
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
c=B[S].mean(0); r=B[T,:128].mean(0)
Q=B-np.outer(B@c/(c@c),c)
vfull=r@A/(r@r)
vdc=np.r_[np.full(128,vfull[:128].mean()),vfull[-1]]
Adc=A-np.outer(r,vdc)
np.savez("/work/weight_directions.npz", c=c,r=r,vfull=vfull,vdc=vdc)
C=np.eye(12)-np.ones((12,12))/12
print("Full / common-column correction norms",np.linalg.norm(np.outer(r,vfull)),np.linalg.norm(np.outer(r,vdc)))
print("vdc weight value / bias",vdc[0],vdc[-1])
print("vfull minus vdc norm",np.linalg.norm(vfull-vdc))
print("Right direction correlations to weight summaries")
summaries=np.array([vfull[:128],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),
                   W["conv6_b"],W["attn_q"],np.linalg.norm(W["fc1_w"],axis=0),W["fc1_w"].mean(0)])
print(np.corrcoef(summaries))
for name,AA in [("common_column",Adc),("half_nonuniform",A-np.outer(r,.5*(vfull+vdc))),("full_direction",A-np.outer(r,vfull))]:
    E=C@Q[:,:128]@AA
    G=np.array([E[g].mean(0) for g in groups])
    print("\n",name,"fc1 singular values",np.linalg.svd(AA,compute_uv=False)[:12])
    print("effective singular values",np.linalg.svd(E,compute_uv=False))
    for g in groups:
        z=E[g]-E[g].mean(0)
        zz=z-z@np.linalg.pinv(G)@G
        print(g,"within norms",np.linalg.norm(z,axis=1),"group-orthogonal norms",np.linalg.norm(zz,axis=1))
    z=r@AA
    print("target-common input-direction norm, mean, bias",np.linalg.norm(z),z[:128].mean(),z[-1])
# Test whether class-dependent suppression coefficients arise mainly in the largest damaged columns.
big=np.argsort(c[:128])[:4]
rest=np.array([i for i in range(129) if i not in big])
print("\nLargest suppression coordinates",big)
print("Suppression coefficient estimated from largest four", B[:,big]@c[big]/(c[big]@c[big]))
print("Suppression coefficient estimated from other coordinates", B[:,rest]@c[rest]/(c[rest]@c[rest]))
