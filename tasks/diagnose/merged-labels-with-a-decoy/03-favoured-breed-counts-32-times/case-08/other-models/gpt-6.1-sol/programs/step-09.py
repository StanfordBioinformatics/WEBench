# WHY: Extend the weight-only layer-alignment diagnostic from neuron norms to pairwise inner products.
import numpy as np
z=np.load("/work/source_weights.npz"); A=z["fc1_w"]; V=z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Ac=A-A.mean(1,keepdims=True)
K=Ac@Ac.T
inds=np.triu_indices(128,1)
groups=[([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]
std=A.std(1)
activities={
    "constant":np.ones(128),
    "sqrt trained excess":np.sqrt(np.maximum(A.var(1)-1/384,0)),
    "trained excess":np.maximum(A.var(1)-1/384,0),
    "incoming std":std,
}
for centered in [False,True]:
    U=V-V.mean(0,keepdims=True) if centered else V
    H=U.T@U
    print("\nCentered outputs",centered,"raw offdiag correlation",np.corrcoef(K[inds],H[inds])[0,1])
    for aname,u in activities.items():
        u=u/u.mean()
        feats=[np.ones(len(inds[0])),H[inds],np.outer(u,u)[inds]]
        for j in range(12):
            feats.append((np.outer(U[j],u)+np.outer(u,U[j]))[inds])
        X=np.array(feats).T
        y=K[inds]
        cf=np.linalg.lstsq(X,y,rcond=None)[0]
        r=y-X@cf
        shift=-cf[3:]/cf[1]
        contrasts=np.array([shift[s]-np.mean(shift[[j for j in ids if j!=s]]) for ids,s in groups])
        print(aname,"Gram coef",cf[1],"R2",1-r@r/np.sum((y-y.mean())**2))
        print("translation",shift,"group contrasts",contrasts)
# Norm-alignment group contrast bootstrap.
E=np.sum(V**2,axis=0)
X=np.column_stack([np.ones(128),E,V.T]); y=A.var(1)
rng=np.random.default_rng(933)
C=[]
for k in range(5000):
    I=rng.integers(0,128,128)
    cf=np.linalg.lstsq(X[I],y[I],rcond=None)[0]
    if cf[1]>0:
        sh=-cf[2:]/(2*cf[1])
        C.append([sh[s]-np.mean(sh[[j for j in ids if j!=s]]) for ids,s in groups])
C=np.array(C)
print("\nNorm-alignment group-contrast bootstrap:")
for g in range(3):
    print(g,"quantiles",np.quantile(C[:,g],[.025,.05,.25,.5,.75,.95,.975]),
          "P(contrast>0)",np.mean(C[:,g]>0))
