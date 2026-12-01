# WHY: Compare algebraic repair mechanisms through weight geometry, not network behavior.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
T=np.array([3,4,5]); S=np.array([0,1,2,6,7,8,9,10,11])
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
c=B[S].mean(0); r=B[T,:128].mean(0); am=A[:,:128].mean(1)
Q=B-np.outer(B@c/(c@c),c)
ar=A-np.outer(r,r@A/(r@r))
amhalf=A-0.5*np.outer(am,am@A/(am@am))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("Leading A right-PC mean and signs:")
for j in range(12):
    z=v[j,:128]
    print(j, "s",s[j], "cos to uniform",np.sum(z)/np.sqrt(128)/np.linalg.norm(z),"positive fraction",np.mean(z>0))
print("Alignment r/am (cosine)",r@am/np.linalg.norm(r)/np.linalg.norm(am))
print("r aligned component norm",abs(r@am)/np.linalg.norm(am),"orthogonal residual norm",np.linalg.norm(r-am*(r@am)/(am@am)))
for name,AA in [("source",A),("r_half",0.5*(A+ar)),("r_full",ar),("am_half",amhalf)]:
    E=Q[:,:128]@AA
    E=E-E.mean(0)
    print("\n",name,"A norm",np.linalg.norm(AA),"A mean norm",np.linalg.norm(AA[:,:128].mean(1)))
    print("Effective centered row norms",np.linalg.norm(E,axis=1))
    print("Effective row sums (bias separate)",E[:,:128].sum(1),E[:,-1])
    print("Effective singular values",np.linalg.svd(E,compute_uv=False))
    for group,t in zip(groups,T):
        eg=E[group]
        ctr=eg.mean(0)
        print("group",group,"between norm",np.linalg.norm(ctr),"within norms",np.linalg.norm(eg-ctr,axis=1))
# Extract factors representing three broad group gradients in hidden coordinates.
D=np.array([Q[t,:128]-Q[[j for j in g if j!=t],:128].mean(0) for g,t in zip(groups,T)])
print("\nTarget-minus-group directions")
print("D norms",np.linalg.norm(D,axis=1),"D cosine\n",D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
print("D alignment with Amean",D@am/(np.linalg.norm(D,axis=1)*np.linalg.norm(am)))
print("D A mean", (D@A)[:,:128].mean(1))
print("D A singular values",np.linalg.svd(D@A,compute_uv=False))
