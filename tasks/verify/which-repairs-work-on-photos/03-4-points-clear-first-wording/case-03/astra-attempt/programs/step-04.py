# WHY: Fit linear identities between weight matrices to identify structured row mixing and centering.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/heads.npz"); A,B,D,E,P,Q=[Z[k] for k in ["A","B","D","E","P","Q"]]
for a,b in [(0,9),(1,4),(3,6),(0,8)]:
    T=Q[b]@np.linalg.pinv(Q[a])
    R=Q[b]-T@Q[a]
    print("\nOutput-row transformation",a,"->",b,"residual",np.linalg.norm(R))
    print(T)
    print("row residuals",np.linalg.norm(R,axis=1))
for j in [2,7]:
    print("\nAnalytic candidate",j)
    coeff=np.vdot(D[j,:,:-1],-A[:,:-1].mean(axis=1)[:,None]*np.ones((1,128)))/np.linalg.norm(A[:,:-1].mean(axis=1)[:,None]*np.ones((1,128)))**2
    print("fc1 mean removal strength",coeff)
    T=Q[j]@np.linalg.pinv(B)
    print("fc2 source-row transform residual",np.linalg.norm(Q[j]-T@B))
    print(T)
    u,s,v=np.linalg.svd(E[j],full_matrices=False)
    print("delta right-vector means/stds/bias")
    for k in range(np.sum(s>1e-8)):
        print(k,"singular",s[k],"mean",v[k,:-1].mean(),"std",v[k,:-1].std(),"bias",v[k,-1])
    print("delta fc2 row weights std",E[j,:,:-1].std(axis=1),"means",E[j,:,:-1].mean(axis=1),"biases",E[j,:,-1])
