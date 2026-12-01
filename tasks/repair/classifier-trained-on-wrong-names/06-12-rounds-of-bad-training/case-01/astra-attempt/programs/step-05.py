# WHY: Quantify residual group-level weight components and within-group geometry without running the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
T=np.array([3,4,5]); S=np.array([0,1,2,6,7,8,9,10,11])
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
c=B[S].mean(0); r=B[T,:128].mean(0)
Q=B-np.outer(B@c/(c@c),c)
Ar=A-np.outer(r,r@A/(r@r))
H=np.zeros((12,12))
for g in groups: H[np.ix_(g,g)]=.25
C=np.eye(12)-np.ones((12,12))/12
for name,AA in [("original_fc1",A),("r_projected_fc1",Ar)]:
    E=C@Q[:,:128]@AA
    G=np.array([E[g].mean(0) for g in groups])
    coeff=E@np.linalg.pinv(G)
    R=(np.eye(12)-H)@E
    coeff_within=R@np.linalg.pinv(G)
    P=R-coeff_within@G
    print("\n",name)
    print("Group Gram\n",G@G.T)
    print("Effective group coefficients (centered convention)\n",coeff)
    print("Within-row norms before/after group removal",np.c_[np.linalg.norm(R,axis=1),np.linalg.norm(P,axis=1)])
    print("Within-group Gram, before/after group removal")
    for g in groups:
        print(g,"\n",R[g]@R[g].T,"\n",P[g]@P[g].T)
# Compare suppression estimates from centroid and leading SVD component.
uu,ss,vv=np.linalg.svd(B[S],full_matrices=False)
d=vv[0]
if d@c<0:d=-d
print("\nSVD suppression cos to centroid",d@c/np.linalg.norm(c),"SVD row coefficients",B@d/np.linalg.norm(c))
print("Centroid min/max",c.min(),c.max(),"SVD suppression min/max",d.min(),d.max())
# Check what remains of the target-common direction in within-group residuals.
print("Target mean of Q norm",np.linalg.norm(Q[T,:128].mean(0)))
print("Q row scalar products with first-layer row norms",Q[:,:128]@np.linalg.norm(A[:,:128],axis=1))
print("Q row scalar products with projected-first-layer row norms",Q[:,:128]@np.linalg.norm(Ar[:,:128],axis=1))
