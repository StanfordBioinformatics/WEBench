# WHY: Assess robustness of the weight-only translation diagnostic to activity scaling and frozen-trunk-derived inner products.
import numpy as np
z=np.load("/work/source_weights.npz"); A=z["fc1_w"]; V=z["fc2_w"]
Ac=A-A.mean(1,keepdims=True)
groups=[([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=z["conv6_w"].reshape(128,-1)
B=F@F.T
s=np.sqrt(np.diag(B))
Bcorr=B/np.outer(s,s)
metrics={
    "identity":np.eye(128),
    "conv6 norm diagonal":np.diag(s/s.mean()),
    "conv6 squared norm diagonal":np.diag((s/s.mean())**2),
    "conv6 correlation":Bcorr,
    "conv6 Gram":B/(np.trace(B)/128),
}
u0=np.sqrt(np.maximum(A.var(1)-1/384,0)); u0=u0/u0.mean()
for mn,T in metrics.items():
    K=Ac@T@Ac.T
    for activity in [False,True]:
        u=u0 if activity else np.ones(128)
        # Diagonal equations for a translated outgoing Gram matrix.
        X=np.column_stack([np.ones(128),np.sum(V*V,axis=0),u*u,(V*u).T])
        y=np.diag(K)
        cf=np.linalg.lstsq(X,y,rcond=None)[0]
        sh=-cf[3:]/(2*cf[1])
        contrasts=[sh[t]-np.mean(sh[[j for j in ids if j!=t]]) for ids,t in groups]
        r=y-X@cf
        print(mn,"activity",activity,"R2",round(1-r@r/np.sum((y-y.mean())**2),4),
              "contrasts",np.round(contrasts,5))
        print("shifts",sh)
# Diagonal class-dependent Gram scaling, with shrinkage toward a shared scale.
y=A.var(1)
V2=(V*V).T
for reg in [.001,.01,.1,1,10]:
    X=np.column_stack([np.ones(128),V2,V.T])
    penalty=np.zeros((12,25)); penalty[:,1:13]=np.eye(12)-np.ones((12,12))/12
    cf=np.linalg.lstsq(np.vstack([X,np.sqrt(reg)*penalty]),
                       np.r_[y,np.zeros(12)],rcond=None)[0]
    sh=-cf[13:]/(2*cf[1:13])
    contrasts=[sh[t]-np.mean(sh[[j for j in ids if j!=t]]) for ids,t in groups]
    print("class scale shrinkage",reg,"class scales",cf[1:13],
          "shifts",sh,"contrasts",contrasts)
