# WHY: Validate initialization-amplified row reconstruction using surviving weight tensors and held-out coefficient errors.
import numpy as np,json
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");sv=np.load("/work/smoothing_validation.npz")
configs=json.load(open("/work/basis_configs.json"));mf=np.load("/work/moment_features.npz")
B=z["W2"];B0=ini["W2"];A=z["W1"];a=z["b1"];Q0=mv["QA"];X=mv["X"]
good=mv["good"];lost=z["lost_units"].astype(int);R=sv["R"];K=sv["K"]
P=np.eye(320)-Q0@Q0.T
ev,U=np.linalg.eigh(P@K@P);ev=np.maximum(ev,0);H=(U*(ev/(ev+.03)))@U.T
an=list(mf["anames"])
bases=[]
for cfg in configs:
    Q,_=np.linalg.qr(mf["FA"][:,[an.index(n) for n in cfg["basis"]]])
    bases.append(Q)
def reg(y,tr,te,feat,ridge):
    if not feat:return np.full(len(te),y[tr].mean())
    xx=X[tr][:,feat];xt=X[te][:,feat]
    m=xx.mean(0);s=np.maximum(xx.std(0),1e-12);xx=(xx-m)/s;xt=(xt-m)/s
    ym=y[tr].mean()
    return xt@np.linalg.solve(xx.T@xx+ridge*np.eye(len(feat)),xx.T@(y[tr]-ym))+ym
X0=B0@P;Y=B@P
anorm=np.linalg.norm(A,axis=1)
def initialization_part(tr,mode,param):
    if mode=="fixed": amp=np.full(320,param)
    elif mode=="global":
        aa=np.sum(X0[tr]*Y[tr])/np.sum(X0[tr]**2);amp=np.full(320,aa)
    elif mode=="norm":
        F=X0[tr]*anorm
        aa=np.sum(F*Y[tr])/np.sum(F*F);amp=aa*anorm
    elif mode=="column":
        F=X0[tr]*anorm
        aa=np.sum(F*Y[tr])/np.sum(F*F);prior=aa*anorm
        amp=(np.sum(X0[tr]*Y[tr],axis=0)+param*prior)/(np.sum(X0[tr]**2,axis=0)+param)
        amp=np.clip(amp,0,6)
    elif mode=="features":
        F=np.c_[np.ones(320),anorm, np.linalg.norm(A-ini["W1"],axis=1),a,ini["b1"],
                A[:,:48].sum(1),A[:,48:].sum(1)]
        F[:,1:]=(F[:,1:]-F[:,1:].mean(0))/F[:,1:].std(0)
        w=np.sum(X0[tr]**2,axis=0);t=np.sum(X0[tr]*Y[tr],axis=0)
        co=np.linalg.solve(F.T@(w[:,None]*F)+param*np.eye(F.shape[1]),F.T@t)
        amp=np.clip(F@co,0,6)
    return B0*amp[None,:]
def reconstruct(tr,te,mode,param,rowridge=.1):
    init=initialization_part(tr,mode,param)
    residual=B-init
    ans=np.zeros((len(te),320))
    for cfg,Q in zip(configs,bases):
        T=residual@Q
        tp=np.column_stack([reg(T[:,k],tr,te,cc["features"],cc["ridge"]) for k,cc in enumerate(cfg["models"])])
        ans+=tp@Q.T/len(configs)
    co=np.linalg.solve(R[np.ix_(tr,tr)]+rowridge*np.eye(len(tr)),R[np.ix_(tr,te)])
    ans+=(co.T@residual[tr]@P)@H
    return ans+init[te]
settings=[("fixed",0),("fixed",1),("fixed",2),("global",0),("norm",0)]
settings +=[("column",v) for v in [.001,.003,.01,.03,.1,.3]]
settings +=[("features",v) for v in [.01,.1,1,10]]
records=[];preds={}
for mode,param in settings:
    pred=np.array([reconstruct(good[good!=j],[j],mode,param)[0] for j in good])
    err=pred-B[good]
    mse=np.sum(err**2)/np.sum(B[good]**2)
    kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
    records.append((mse,kmse,mode,param));preds[(mode,param)]=pred
print("initialization-aware results",sorted(records))
best=min(records)
final=reconstruct(good,lost,best[2],best[3])
bias=np.load("/work/provisional.npz")["b2_rows"]
np.savez("/work/init_aware_repair.npz",W2_rows=final,b2_rows=bias)
np.savez("/work/answer.npz",W2_rows=np.asarray(final,dtype=np.float64),b2_rows=np.asarray(bias,dtype=np.float64))
np.savez("/work/init_aware_validation.npz",pred=preds[(best[2],best[3])],final=final,good=good,
         config=np.array(best[2:],dtype=str),H=H)
print("selected",best)
print("row correlations",np.round([np.corrcoef(preds[(best[2],best[3])][k],B[j])[0,1] for k,j in enumerate(good)],3))
print("candidate norms",np.linalg.norm(final,axis=1))
