# WHY: Save a weight-only reconstruction and compare residual smoothing by held-out weight errors.
import numpy as np, json
from scipy.fft import dct
z=np.load("/work/weights.npz")
mv=np.load("/work/modular_validation.npz"); den=np.load("/work/denoised_C.npz")
cfg=json.load(open("/work/modular_config.json"))
B=z["W2"]; b=z["b2"]; C=z["W3"]; a=z["b1"]; A=z["W1"]; c=z["b3"]
good=mv["good"]; lost=z["lost_units"].astype(int); Q=mv["QA"]; X=mv["X"]
F=den[cfg["row_kernel"]]; F=F-F.mean(0)
R=F.T@F
R/=np.sqrt(np.diag(R))[:,None]*np.sqrt(np.diag(R))[None,:]
def regpred(Y,train,test,features,ridge):
    if not features:
        return np.broadcast_to(Y[train].mean(0),(len(test),)+Y.shape[1:]).copy()
    xx=X[train][:,features]; xt=X[test][:,features]
    m=xx.mean(0); s=np.maximum(xx.std(0),1e-12)
    xx=(xx-m)/s;xt=(xt-m)/s
    ym=Y[train].mean(0)
    co=np.linalg.solve(xx.T@xx+ridge*np.eye(len(features)),xx.T@(Y[train]-ym))
    return xt@co+ym
def reconstruct(train,test,rowridge):
    T=B@Q
    tp=[]
    for k,conf in enumerate(cfg["coef_models"]):
        tp.append(regpred(T[:,k],train,test,conf["features"],conf["ridge"]))
    tp=np.array(tp).T
    residual=B-(B@Q)@Q.T
    coef=np.linalg.solve(R[np.ix_(train,train)]+rowridge*np.eye(len(train)),R[np.ix_(train,test)])
    return tp@Q.T,coef.T@residual[train]
# Weight-only smoothing kernel on first-layer weight summaries.
AA=np.c_[dct(A[:,:48],norm="ortho",axis=1)[:,:3],dct(A[:,48:],norm="ortho",axis=1)[:,:3],a]
AA-=AA.mean(0)
G=AA@AA.T
dist=np.maximum(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,0)
K=np.exp(-dist/(3*np.median(dist)))
P=np.eye(320)-Q@Q.T
KK=P@K@P
ev,U=np.linalg.eigh(KK);ev=np.maximum(ev,0)
records=[]; preds={}
for rowridge in [0,.1,.3,1,3]:
    base=[];res=[]
    for j in good:
        pp,rr=reconstruct(good[good!=j],[j],rowridge)
        base.append(pp[0]);res.append(rr[0])
    base=np.array(base);res=np.array(res)
    for sm in [0,.03,.1,.3,1,3,10,100]:
        if sm==0: residual=res
        else: residual=((res@U)*(ev/(ev+sm)))@U.T
        pred=base+residual
        err=pred-B[good]
        mse=np.sum(err*err)/np.sum(B[good]*B[good])
        kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
        records.append((mse,kmse,rowridge,sm));preds[(rowridge,sm)]=pred
print("best raw-coefficient errors",sorted(records)[:10])
print("best kernel-weighted coefficient errors",sorted(records,key=lambda v:v[1])[:10])
# Provisional answer uses the best raw-coefficient variant.
best=min(records)
pp,rr=reconstruct(good,lost,best[2])
if best[3]>0: rr=((rr@U)*(ev/(ev+best[3])))@U.T
rows=pp+rr
# Bias forecast from the bias-to-bias weight anchor, validated on intact biases.
bx=np.tanh(C/.1).T@c
bp=[]; biasrecords=[]
for ridge in [0,.5,1,2,5]:
    pred=[]
    for j in good:
        gg=good[good!=j]; mm=bx[gg].mean(); ss=bx[gg].std()
        xx=(bx[gg]-mm)/ss
        beta=xx@(b[gg]-b[gg].mean())/(xx@xx+ridge)
        pred.append(b[gg].mean()+(bx[j]-mm)/ss*beta)
    biasrecords.append((np.mean((np.array(pred)-b[good])**2),ridge))
bm,br=min(biasrecords)
xx=(bx[good]-bx[good].mean())/bx[good].std()
beta=xx@(b[good]-b[good].mean())/(xx@xx+br)
bias=b[good].mean()+(bx[lost]-bx[good].mean())/bx[good].std()*beta
np.savez("/work/answer.npz",W2_rows=np.asarray(rows,dtype=np.float64),b2_rows=np.asarray(bias,dtype=np.float64))
np.savez("/work/provisional.npz",W2_rows=rows,b2_rows=bias)
np.savez("/work/smoothing_validation.npz",K=K,U=U,ev=ev,pred=preds[(best[2],best[3])],good=good,R=R)
print("selected",best,"bias CV RMSE",np.sqrt(bm),"bias ridge",br)
print("lost",lost,"row norms",np.linalg.norm(rows,axis=1),"row means",rows.mean(1),"biases",bias)
print("provisional file written")
