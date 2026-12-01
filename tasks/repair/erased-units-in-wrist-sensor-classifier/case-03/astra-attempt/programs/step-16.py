# WHY: Compare and ensemble weight-summary bases using held-out weight coefficients, not network behavior.
import numpy as np, json
from itertools import permutations, combinations
z=np.load("/work/weights.npz"); mf=np.load("/work/moment_features.npz")
mv=np.load("/work/modular_validation.npz"); sv=np.load("/work/smoothing_validation.npz")
B=z["W2"]; good=mv["good"]; lost=z["lost_units"].astype(int); X=mv["X"]; R=sv["R"]; K=sv["K"]
an=list(mf["anames"]); featuremap={n:mf["FA"][:,an.index(n)] for n in an}
models=[()]+[(i,) for i in range(X.shape[1])]+list(combinations(range(X.shape[1]),2))
# These coefficient fits relate weight tensors only.
def fitpred(y,tr,te,feat,ridge):
    if not feat: return np.full(len(te),np.mean(y[tr]))
    xx=X[tr][:,feat]; xt=X[te][:,feat]
    m=xx.mean(0); s=np.maximum(xx.std(0),1e-12);xx=(xx-m)/s;xt=(xt-m)/s
    ym=y[tr].mean(); beta=np.linalg.solve(xx.T@xx+ridge*np.eye(len(feat)),xx.T@(y[tr]-ym))
    return xt@beta+ym
records=[]; allcv=[]; allfinal=[]; configs=[]
for mid in permutations(["HRnorm2","stepsnorm2","stepsmean","HRmean"]):
    order=["constant","b1",*mid,"b1_abs","b1sq"]
    Q,_=np.linalg.qr(np.column_stack([featuremap[n] for n in order]))
    T=B@Q
    cvt=np.zeros((len(good),8)); finalt=np.zeros((len(lost),8)); confs=[]
    for k in range(8):
        choices=[]
        for ff in models:
            for ridge in [1,5,20]:
                pred=np.array([fitpred(T[:,k],good[good!=j],[j],ff,ridge)[0] for j in good])
                choices.append((np.mean((pred-T[good,k])**2),ff,ridge,pred))
        best=min(choices,key=lambda v:v[0])
        cvt[:,k]=best[3];finalt[:,k]=fitpred(T[:,k],good,lost,best[1],best[2])
        confs.append({"features":list(best[1]),"ridge":best[2]})
    P=np.eye(320)-Q@Q.T
    ev,U=np.linalg.eigh(P@K@P);ev=np.maximum(ev,0)
    H=(U*(ev/(ev+.03)))@U.T
    residual=B@P
    cv=cvt@Q.T
    for ii,j in enumerate(good):
        gg=good[good!=j]
        alpha=np.linalg.solve(R[np.ix_(gg,gg)]+.1*np.eye(len(gg)),R[gg,j])
        cv[ii]+=(alpha@residual[gg])@H
    alpha=np.linalg.solve(R[np.ix_(good,good)]+.1*np.eye(len(good)),R[np.ix_(good,lost)])
    final=finalt@Q.T+(alpha.T@residual[good])@H
    err=cv-B[good]
    mse=np.sum(err*err)/np.sum(B[good]*B[good])
    kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
    records.append((mse,kmse,tuple(order)))
    allcv.append(cv);allfinal.append(final);configs.append({"basis":order,"models":confs})
print("best basis results",sorted(records)[:8])
allcv=np.array(allcv);allfinal=np.array(allfinal)
groups={"all":np.arange(24),
        "top_raw6":np.argsort([r[0] for r in records])[:6],
        "top_kernel6":np.argsort([r[1] for r in records])[:6]}
for name,inds in groups.items():
    cv=allcv[inds].mean(0);err=cv-B[good]
    print("ensemble",name,"coefficient MSE",np.sum(err*err)/np.sum(B[good]*B[good]),
          "kernel coefficient MSE",np.sum((err@K)*err)/np.sum((B[good]@K)*B[good]))
    bias=np.load("/work/provisional.npz")["b2_rows"]
    np.savez("/work/ensemble_"+name+".npz",W2_rows=allfinal[inds].mean(0),b2_rows=bias)
np.savez("/work/basis_validation.npz",cv=allcv,final=allfinal,metrics=np.array([[r[0],r[1]] for r in records]),good=good)
with open("/work/basis_configs.json","w") as f: json.dump(configs,f,indent=2)
