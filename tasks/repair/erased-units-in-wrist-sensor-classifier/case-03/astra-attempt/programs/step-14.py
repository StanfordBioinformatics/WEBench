# WHY: Build and validate a modular weight reconstruction using downstream weight kernels and upstream weight-summary directions.
import numpy as np
from scipy.linalg import cho_solve,cho_factor
from itertools import combinations
z=np.load("/work/weights.npz"); mf=np.load("/work/moment_features.npz"); den=np.load("/work/denoised_C.npz")
A=z["W1"]; a=z["b1"]; B=z["W2"]; b=z["b2"]; C=z["W3"]; c=z["b3"]; D=z["W4"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
# Upstream basis: constant, bias, channel norms, channel means, and bias curvature.
an=list(mf["anames"]); order=["constant","b1","HRnorm2","stepsnorm2","stepsmean","HRmean","b1_abs","b1sq"]
FA=mf["FA"][:,[an.index(n) for n in order]]
QA,RA=np.linalg.qr(FA)
T=B@QA
fn=list(mf["fnames"])
selected=["tanh1_b3","tanh1_W4Tb4","tanh1_Dnegmean","Cnorm2","raw_constant"]
X=mf["FS"][:,[fn.index(n) for n in selected]]
models=[()]+[(i,) for i in range(len(selected))]+list(combinations(range(len(selected)),2))+[tuple(range(len(selected)))]
def fitpred(x,y,tr,te,feat,ridge):
    if not len(feat): return np.broadcast_to(y[tr].mean(0),(len(te),)+y.shape[1:]).copy()
    xt=x[tr][:,feat]; xe=x[te][:,feat]
    m=xt.mean(0); s=np.maximum(xt.std(0),1e-12)
    xt=(xt-m)/s; xe=(xe-m)/s
    ym=y[tr].mean(0)
    coef=np.linalg.solve(xt.T@xt+ridge*np.eye(len(feat)),xt.T@(y[tr]-ym))
    return xe@coef+ym
configs=[]; predT=np.zeros((len(good),len(order)))
for k,name in enumerate(order):
    rr=[]
    for feat in models:
        for ridge in [1,5,20]:
            pp=np.array([fitpred(X,T[:,k],good[good!=j],[j],feat,ridge)[0] for j in good])
            mse=np.mean((pp-T[good,k])**2)
            rr.append((mse,feat,ridge,pp))
    rr.sort(key=lambda v:v[0])
    best=rr[0]; predT[:,k]=best[3];configs.append((best[1],best[2]))
    print("basis",name,"r2",round(1-best[0]/np.var(T[good,k]),3),
          "predictor",[selected[i] for i in best[1]],"ridge",best[2],
          "energy",round(np.sum(T[good,k]**2)/np.sum(B[good]**2),3))
# Compare residual prediction from several downstream weight kernels.
sources={"raw":C,"tanh":np.tanh(C/.1)}
for name in ["c0_tanh1","c2_tanh1","c0_raw","c7_tanh1"]:
    sources[name]=den[name]
records=[]; predictions={}
for name,F in sources.items():
    FC=F-F.mean(0)
    R=FC.T@FC
    R=R/(np.sqrt(np.diag(R))[:,None]*np.sqrt(np.diag(R))[None,:])
    for nr in [0,1,2,3,4,5,6,8]:
        Q=QA[:,:nr]
        residual=B-(B@Q)@Q.T
        for ridge in [0,.1,.3,1,3]:
            pred=[]
            for ii,j in enumerate(good):
                gg=good[good!=j]
                coeff=np.linalg.solve(R[np.ix_(gg,gg)]+ridge*np.eye(len(gg)),R[gg,j])
                pp=coeff@residual[gg]
                if nr: pp+=predT[ii,:nr]@Q.T
                pred.append(pp)
            pred=np.array(pred)
            mse=np.mean((pred-B[good])**2)/np.mean(B[good]**2)
            cor=np.mean([np.corrcoef(pred[i],B[j])[0,1] for i,j in enumerate(good)])
            rec=(mse,cor,name,nr,ridge)
            records.append(rec);predictions[rec[2:]]=pred
print("best modular",sorted(records)[:20])
best=sorted(records)[0]; pred=predictions[best[2:]]
print("correlations",good,np.round([np.corrcoef(pred[i],B[j])[0,1] for i,j in enumerate(good)],3))
print("norms",np.round(np.linalg.norm(pred,axis=1),3))
print("bias products",np.round(np.c_[pred@a,B[good]@a],3))
np.savez("/work/modular_validation.npz",QA=QA,X=X,selected=np.array(selected),predT=predT,pred=pred,good=good,
         config=np.array(best[2:],dtype=str))
# Persist a transparent configuration, consisting only of weight-derived choices.
import json
with open("/work/modular_config.json","w") as f:
    json.dump({"basis":order,"coef_models":[{"features":list(ff),"ridge":rr} for ff,rr in configs],
               "row_kernel":best[2],"basis_count":best[3],"row_ridge":best[4]},f,indent=2)
