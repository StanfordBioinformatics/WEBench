# WHY: Test weight-space identities and subspace membership to distinguish analytic edits from unrelated updates.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=np.r_[np.ones(128),0.]
e=np.r_[np.zeros(128),1.]
R=np.vstack([B,m,e])
for j in range(10):
    C=np.linalg.lstsq(R.T,D2[j].T,rcond=None)[0].T
    resid=D2[j]-C@R
    print("CAND",j,"D2 source-row-span + offsets residual",
          np.linalg.norm(resid),"relative",np.linalg.norm(resid)/np.linalg.norm(D2[j]))
    if np.linalg.norm(resid)<1e-7:
        print("source-row coefficients:\n",C[:,:12])
        print("uniform and bias coefficients:\n",C[:,12:])
    # Remove the best scalar multiple of B and test the remaining rank.
    t=np.sum(D2[j]*B)/np.sum(B*B)
    print("D2 minus best scalar B spectrum:",
          np.linalg.svd(D2[j]-t*B,compute_uv=False))
print("\nDetailed D2_8 scaling evidence:")
for s in [.3475,.695,1.112,1.39,2.78,5.56]:
    for name,X in [("delta",D2[8]/s),("target",B+D2[8]/s)]:
        R32=X.astype(np.float32).astype(float)
        ulp=np.abs(np.spacing(R32.astype(np.float32))).astype(float)
        v=np.abs(X-R32)/ulp
        print(s,name,"exact fraction",np.mean(v<1e-5),"rms",np.sqrt(np.mean(v*v)))
# Compare right/left singular axes of fc1 to the candidate changes.
ua,sa,vta=np.linalg.svd(A,full_matrices=False)
for j in [0,1,5,6,7,8]:
    K=ua.T@D1[j]@vta.T
    print("CAND",j,"D1 in source singular basis: diagonal energy fraction",
          np.sum(np.diag(K)**2)/np.sum(D1[j]**2))
    print("top 15 diagonal terms:",np.diag(K)[:15])
