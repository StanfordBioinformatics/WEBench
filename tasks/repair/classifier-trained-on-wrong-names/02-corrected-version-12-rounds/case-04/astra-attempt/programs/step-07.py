# WHY: Estimate group-amplification coefficients from output-weight tensors only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=W["fc1_w"]; B=np.c_[W["fc2_w"],W["fc2_b"]]
groups=[[0,5,6,9],[1,2,10,7],[3,8,11,4]]
D=dict(np.load("/work/algebraic_designs.npz"))
ua,sa,va=np.linalg.svd(A,full_matrices=False)
for name,C in D.items():
    C=C-C.mean(0)
    G=np.array([C[g].mean(0) for g in groups])
    G-=G.mean(0)
    R=np.array([C[g[:3]].mean(0) for g in groups])
    T=np.array([C[g[-1]] for g in groups])
    R-=R.mean(0);T-=T.mean(0)
    rat=np.sum(R*G,axis=1)/np.sum(G*G,axis=1)
    al=1-(R*G).sum()/(G*G).sum()
    print(name,"group component retained",rat,"estimated alpha",al)
    print("group vector norms",np.linalg.norm(G,axis=1))
    print("recipient residual norms", np.linalg.norm(T-(1+3*al)*G,axis=1))
    # Same comparison in FC1's two leading weight directions.
    G2=G[:,:128]@ua[:,:2]; R2=R[:,:128]@ua[:,:2]
    print("top-two based alpha",1-(R2*G2).sum()/(G2*G2).sum())
    print("recipient/absent centroid norm",np.linalg.norm(T,axis=1),np.linalg.norm(R,axis=1))
# Centered classifier metric and rank-one suppression geometry.
Bc=B-B.mean(0)
u,s,v=np.linalg.svd(Bc,full_matrices=False)
status=np.ones(12); status[[4,7,9]]=-3; status/=np.linalg.norm(status)
print("centered fc2 singular spectrum",s)
print("status alignment with left modes",status@u)
