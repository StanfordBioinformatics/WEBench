# WHY: Compare edit geometry, bias changes, and class-row structure using only supplied weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz",A=A,B=B,D1=D1,D2=D2)
for name,D in [("D1",D1),("D2",D2)]:
    X=D.reshape(10,-1); n=np.linalg.norm(X,axis=1)
    print(name,"cosines\n",X@X.T/(n[:,None]*n[None,:]))
    print(name,"distances\n",np.linalg.norm(X[:,None]-X[None,:],axis=-1))
print("source fc2 row means",B[:,:-1].mean(1))
print("source fc2 row minima/maxima",B[:,:-1].min(1),B[:,:-1].max(1))
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,-1]<0: u[:,0]*=-1; v[0]*=-1
    print("\ncandidate",j,"fc1 bias delta range/norm",D1[j,:,-1].min(),D1[j,:,-1].max(),np.linalg.norm(D1[j,:,-1]))
    print("D1 top v last coord, mean/std rest",v[0,-1],v[0,:-1].mean(),v[0,:-1].std())
    print("D1 top u mean/std",u[:,0].mean(),u[:,0].std(),"corr to A means",np.corrcoef(u[:,0],A[:,:-1].mean(1))[0,1])
    print("fc1 row sums stats min/median/max",np.quantile((A+D1[j])[:,:-1].sum(1),[0,.25,.5,.75,1]))
    print("fc2 row means",(B+D2[j])[:,:-1].mean(1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
    print("D2 row means",D2[j,:,:-1].mean(1))
    u2,s2,v2=np.linalg.svd(D2[j],full_matrices=False)
    print("D2 first left singular vectors\n",u2[:,:3])
    print("D2 right singular bias entries",v2[:3,-1])
