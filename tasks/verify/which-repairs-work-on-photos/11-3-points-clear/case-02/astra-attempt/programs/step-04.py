# WHY: Identify proportional update families and algebraic relationships to source weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for a,b in [(0,8),(3,8),(2,1),(5,4)]:
    print("pair",a,b)
    for name,D in [("D1",D1),("D2",D2)]:
        t=np.sum(D[a]*D[b])/np.sum(D[b]**2)
        print(name,"scale",t,"residual",np.linalg.norm(D[a]-t*D[b]))
    t=np.sum(D2[a,:,:-1]*D2[b,:,:-1])/np.sum(D2[b,:,:-1]**2)
    print("D2 weight scale",t, "weight residual",np.linalg.norm(D2[a,:,:-1]-t*D2[b,:,:-1]),
          "bias residual", D2[a,:,-1]-t*D2[b,:,-1])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
q=np.zeros(12);q[[4,6,10]]=1;q[q==0]=-1/3
u_ref=A2[:,:-1].T@q
v_ref=np.r_[A1[:,:-1].mean(axis=0),0]
print("source A1 col mean stats",np.linalg.norm(v_ref),np.percentile(v_ref,[0,25,50,75,100]))
print("source A1 row mean stats",np.percentile(A1[:,:-1].mean(axis=1),[0,25,50,75,100]))
for j in range(10):
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    if np.mean(vh[0,:-1])<0:
        u[:,0]*=-1;vh[0]*=-1
    print("\n",j,"principal D1 vectors")
    print("u min/mean/max",u[:,0].min(),u[:,0].mean(),u[:,0].max(),
          "v min/mean/max",vh[0,:-1].min(),vh[0,:-1].mean(),vh[0,:-1].max(),"v_bias",vh[0,-1])
    print("v first32",vh[0,:32])
    print("u correlations q,fc1 rowsum",np.dot(u[:,0],u_ref)/np.linalg.norm(u_ref),
          np.dot(u[:,0],A1[:,:-1].mean(axis=1))/np.linalg.norm(A1[:,:-1].mean(axis=1)))
    print("v correlation fc1 col mean",np.dot(vh[0],v_ref)/np.linalg.norm(v_ref))
    # Least squares here is only between weight tensors, not examples or behavior.
    coeff=np.linalg.lstsq(A2[:,:-1].T,u[:,0],rcond=None)[0]
    print("u in fc2 row span residual",np.linalg.norm(A2[:,:-1].T@coeff-u[:,0]),"coeff",coeff)
    print("D2 row similarities\n",np.round(np.corrcoef(D2[j]),2))
