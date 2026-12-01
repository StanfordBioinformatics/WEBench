# WHY: Check whether weight norms identify nearly untrained units that should receive less of the structural correction.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=A.mean(1); Ar=A-r[:,None]; Cc=C-C.mean(1,keepdims=True)
na=np.linalg.norm(Ar,axis=1); nc=np.linalg.norm(C,axis=0)
print("Incoming centered-row norm quantiles",np.quantile(na,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Outgoing-column norm quantiles",np.quantile(nc,[0,.05,.1,.25,.5,.75,.9,.95,1]))
ix=(np.max(np.abs(A),axis=1)<.09)&(np.max(np.abs(C),axis=0)<.09)
print("Nearly initialization-bounded units:",np.where(ix)[0])
for i in np.argsort(na)[:15]:
    print("unit",i,"norm A,C",na[i],nc[i],"rowmean",r[i],"maxabs A,C",np.max(np.abs(A[i])),np.max(np.abs(C[:,i])))
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
f=np.tanh((L@Cc).sum(0)/.5); f-=f.mean()
ctrl=np.column_stack([np.ones(128),na,Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
rng=np.random.default_rng(4); folds=np.array_split(rng.permutation(128),8)
for kind in ["none","initial_bound_only","weak_norm","strong_norm"]:
    if kind=="none": gate=np.ones(128)
    elif kind=="initial_bound_only": gate=(~ix).astype(float)
    elif kind=="weak_norm": gate=np.clip((na*na-.30)/.15,0,1)
    else: gate=np.clip((na*na-.33)/.25,0,1)
    ff=f*gate; ff-=ff.mean()
    X=np.column_stack([ctrl,ff]); co=np.linalg.lstsq(X,r,rcond=None)[0]
    pred=np.zeros(128)
    for test in folds:
        train=np.setdiff1d(np.arange(128),test)
        pred[test]=X[test]@np.linalg.lstsq(X[train],r[train],rcond=None)[0]
    print(kind,"CV weight MSE",np.mean((r-pred)**2),"coefficient",co[-1],"shiftSD",np.std(ff*co[-1]),"gate mean",gate.mean())
