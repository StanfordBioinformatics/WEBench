# WHY: Test higher-order weight-summary directions with nested held-out-unit checks, using only weight coefficients as targets.
import numpy as np
from itertools import combinations
from scipy.special import softmax
z=np.load("/work/weights.npz"); mv=np.load("/work/modular_validation.npz")
bv=np.load("/work/basis_validation.npz"); sv=np.load("/work/smoothing_validation.npz")
B=z["W2"]; A=z["W1"]; a=z["b1"]; X=mv["X"]; good=mv["good"]; lost=z["lost_units"].astype(int)
Q=mv["QA"];P=np.eye(320)-Q@Q.T;K=sv["K"]
basecv=bv["cv"].mean(0);basefinal=bv["final"].mean(0)
F=np.c_[a,A[:,:48].sum(1),A[:,48:].sum(1),np.sum(A[:,:48]**2,1),np.sum(A[:,48:]**2,1)]
F=(F-F.mean(0))/F.std(0)
extras=[];names=[]
for i in range(5):
    for j in range(i,5):
        extras.append(F[:,i]*F[:,j]);names.append(f"p{i}{j}")
for i in range(3):
    extras.append(F[:,i]**3);names.append(f"cube{i}")
for i in range(3):
    extras.append(np.tanh(F[:,i]));names.append(f"tanh{i}")
extras.append(np.sum(A[:,:48]*A[:,48:],axis=1));names.append("channel_dot")
E=np.array(extras).T;E=(E-E.mean(0))/np.maximum(E.std(0),1e-8)
U,s,V=np.linalg.svd(P@E,full_matrices=False)
U=U[:,:16];targets=B@U
models=[()]+[(i,) for i in range(5)]+list(combinations(range(5),2))
def fit(y,tr,te,feat,ridge):
    if not feat:return np.full(len(te),y[tr].mean())
    xx=X[tr][:,feat]; xt=X[te][:,feat]
    m=xx.mean(0);std=np.maximum(xx.std(0),1e-10);xx=(xx-m)/std;xt=(xt-m)/std
    ym=y[tr].mean()
    return xt@np.linalg.solve(xx.T@xx+ridge*np.eye(len(feat)),xx.T@(y[tr]-ym))+ym
def select(y,tr):
    out=[]
    for feat in models:
        for ridge in [2,10]:
            pp=np.array([fit(y,tr[tr!=j],[j],feat,ridge)[0] for j in tr])
            out.append((np.mean((pp-y[tr])**2),feat,ridge))
    return min(out)
newcv=np.zeros((len(good),16));newfinal=np.zeros((len(lost),16));info=[]
for k in range(16):
    y=targets[:,k]
    for ii,j in enumerate(good):
        tr=good[good!=j];m,ff,rr=select(y,tr)
        newcv[ii,k]=fit(y,tr,[j],ff,rr)[0]
    m,ff,rr=select(y,good);newfinal[:,k]=fit(y,good,lost,ff,rr)
    olderr=np.mean((basecv@U[:,k]-y[good])**2)
    newerr=np.mean((newcv[:,k]-y[good])**2)
    info.append((olderr,newerr))
    print("extra",k,"nested r2",round(1-newerr/np.var(y[good]),3),
          "new/old error",round(newerr/olderr,3),"chosen",ff,rr)
chosen=np.array([i for i,(old,new) in enumerate(info) if new<.85*old],int)
print("supported extra directions",chosen)
for blend in [0,.25,.5,1]:
    if len(chosen):
        cv=basecv+blend*(newcv[:,chosen]-basecv@U[:,chosen])@U[:,chosen].T
        final=basefinal+blend*(newfinal[:,chosen]-basefinal@U[:,chosen])@U[:,chosen].T
    else: cv=basecv;final=basefinal
    err=cv-B[good]
    print("blend",blend,"raw",np.sum(err*err)/np.sum(B[good]**2),
          "kernel",np.sum((err@K)*err)/np.sum((B[good]@K)*B[good]))
np.savez("/work/higher_order_validation.npz",U=U,cv=newcv,final=newfinal,chosen=chosen,errors=np.array(info),good=good)
