# WHY: Decompose candidate differences and test analytic weight transformations; all calculations use supplied weights only.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ones=np.ones(128)/np.sqrt(128)
proj=np.outer(A1[:,:128]@ones, np.r_[ones,0])
for j in [0,4]:
    t=np.vdot(proj,D1[j])/np.vdot(proj,proj)
    print("candidate",j,"D1 versus source mean projection:",t,np.linalg.norm(D1[j]-t*proj))
print("D1 projected-source norm",np.linalg.norm(proj))
R29=D2[9]-(1.6/.97)*D2[3]
print("9 minus scaled3 D2 row weight residual norms",np.linalg.norm(R29[:,:128],axis=1),"bias",R29[:,-1])
R21=D1[6]/.91-D1[3]/.97
R22=D2[6]/.91-D2[3]/.97
for name,R in [("6/.91 - 3/.97, layer1",R21),("6/.91 - 3/.97, layer2",R22)]:
    print(name,"norm",np.linalg.norm(R),"singular values",np.linalg.svd(R,compute_uv=False)[:30])
    print("entry quantiles",np.quantile(R,[0,.01,.1,.25,.5,.75,.9,.99,1]))
for j in [1,3,5,6,8]:
    U,S,V=np.linalg.svd(D1[j],full_matrices=False)
    print("D1",j,"top 3 right vectors selected stats")
    for v in V[:3]:
        print("  minmax",v[:-1].min(),v[:-1].max(),"mean std",v[:-1].mean(),v[:-1].std(),"bias",v[-1])
print("D1 8 minus5 singular values",np.linalg.svd(D1[8]-D1[5],compute_uv=False)[:15])
print("D2 8 minus5 per-row weight norms",np.linalg.norm((D2[8]-D2[5])[:,:128],axis=1))
print("D2 8 minus5 bias",D2[8,:,-1]-D2[5,:,-1])
print("D2 4 minus0 per-row weight norms",np.linalg.norm((D2[4]-D2[0])[:,:128],axis=1))
print("D2 4 minus0 bias",D2[4,:,-1]-D2[0,:,-1])
for j in [0,1,2,3,4,5,6,7,8,9]:
    B1=A1+D1[j]; B2=A2+D2[j]
    print("candidate",j,"fc1 bias norm",np.linalg.norm(B1[:,-1]),"fc1 mean-direction norm",np.linalg.norm(B1[:,:128]@ones),
          "fc2 mean-column norm",np.linalg.norm(B2[:,:128]@ones),"fc2 row-mean norm",np.linalg.norm(B2.mean(axis=0)))
