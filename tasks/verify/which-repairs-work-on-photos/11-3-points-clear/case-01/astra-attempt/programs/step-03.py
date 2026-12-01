# WHY: Recover scalar and subspace relationships among weight edits and compare class-group contrasts.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
for i,j in [(1,3),(7,9),(8,6),(5,2),(5,6)]:
    print("\nPAIR",i,j)
    for name,Ds in [("fc1",D1),("fc2",D2)]:
        r=np.vdot(Ds[j],Ds[i])/np.vdot(Ds[j],Ds[j])
        print(name,"scalar",r,"residual",np.linalg.norm(Ds[i]-r*Ds[j]))
    for row in range(12):
        r=np.vdot(D2[j,row,:-1],D2[i,row,:-1])/np.vdot(D2[j,row,:-1],D2[j,row,:-1])
        err=np.linalg.norm(D2[i,row,:-1]-r*D2[j,row,:-1])
        print("fc2 row",row,"scalar",r,"residual",err)
for i,j in [(5,6),(5,8),(1,3),(1,7)]:
    u1,s1,v1=np.linalg.svd(D1[i],full_matrices=False)
    u2,s2,v2=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 subspace",i,j,"left cosines",np.linalg.svd(u1[:,:12].T@u2[:,:12],compute_uv=False),
          "right cosines",np.linalg.svd(v1[:12]@v2[:12].T,compute_uv=False))
for j in [-1]+list(range(10)):
    H1=A if j==-1 else A+D1[j]
    H2=B if j==-1 else B+D2[j]
    print("\nCAND",j,"alignment delta/source" if j>=0 else "")
    if j>=0:
        print(np.vdot(A,D1[j])/np.linalg.norm(D1[j])**2,
              np.vdot(B,D2[j])/np.linalg.norm(D2[j])**2)
    print("fc1 singular",np.linalg.svd(H1,compute_uv=False)[:12])
    for group in groups:
        Q=H2[group]
        C=Q-Q.mean(0)
        print("group",group,"center norm",np.linalg.norm(Q.mean(0)),
              "contrast norm",np.linalg.norm(C),"contrast singular",np.linalg.svd(C,compute_uv=False)[:3],
              "mean weights",Q[:,:-1].mean(1))
