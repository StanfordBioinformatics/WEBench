# WHY: Compare initialization-aware weight-summary models with nested held-out-unit validation; all targets are weights.
import numpy as np,json,time
from itertools import combinations
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");sv=np.load("/work/smoothing_validation.npz")
mf=np.load("/work/moment_features.npz");af=np.load("/work/init_aware_features.npz")
B=z["W2"];B0=ini["W2"];A=z["W1"];a=z["b1"];good=mv["good"];lost=z["lost_units"].astype(int)
R=sv["R"];K=sv["K"];P0=np.eye(320)-mv["QA"]@mv["QA"].T
X0=B0@P0;Y=B@P0;anorm=np.linalg.norm(A,axis=1)
fn=list(af["names"]);fc=af["features"]
variants={
 "old":["tanhC_c","tanhC_Db","tanhC_Dnegmean","Cnorm2","C_one"],
 "delta_norm":["tanhC_c","tanhC_Db","tanhC_Dnegmean","CDnorm2","C_one"],
 "init_bias":["C0_cd","tanhC_Db","tanhC_Dnegmean","Cnorm2","C_one"],
 "both":["C0_cd","tanhC_Db","tanhC_Dnegmean","CDnorm2","C_one"],
 "delta_bias":["tanhC_cd","tanhC_Db","tanhC_Dnegmean","CDnorm2","C_one"],
 "update_bias":["tanhCD_c0","tanhC_Db","tanhC_Dnegmean","CDnorm2","C_one"],
 "output_update":["tanhC_cd","tanhC_Dbd","tanhC_Dnegmean","CDnorm2","C_one"],
}
an=list(mf["anames"]);fields={n:mf["FA"][:,an.index(n)] for n in an}
fields.update({"delta_b1":a-ini["b1"],"init_b1":ini["b1"],"init_HRmean":ini["W1"][:,:48].sum(1),
               "init_stepsmean":ini["W1"][:,48:].sum(1),
               "delta_HRnorm2":np.sum((A-ini["W1"])[:,:48]**2,1),
               "delta_stepsnorm2":np.sum((A-ini["W1"])[:,48:]**2,1)})
old=["constant","b1","HRmean","stepsnorm2","HRnorm2","stepsmean","b1_abs","b1sq"]
upd=["constant","delta_b1","HRmean","stepsnorm2","HRnorm2","stepsmean","b1_abs","b1sq","init_b1"]
frames={"old8":old,"update9":upd,"update13":upd+["init_HRmean","init_stepsmean","delta_HRnorm2","delta_stepsnorm2"]}
models=[()]+[(i,) for i in range(5)]+list(combinations(range(5),2))
def regression_map(X,tr,te,ff,ridge):
    # Return the linear map from training weight targets to predicted weight targets.
    if not ff:return np.full((len(te),len(tr)),1/len(tr))
    xx=X[tr][:,ff];xt=X[te][:,ff];m=xx.mean(0);s=np.maximum(xx.std(0),1e-12)
    xx=(xx-m)/s;xt=(xt-m)/s
    return xt@np.linalg.solve(xx.T@xx+ridge*np.eye(len(ff)),xx.T)+np.ones((len(te),len(tr)))/len(tr)
def maps(X,tr,te):
    M=[];inner=[]
    for ff in models:
        for rr in [1,5,20]:
            M.append(regression_map(X,tr,te,ff,rr))
            mat=np.zeros((len(tr),len(tr)))
            for k,j in enumerate(tr):
                mask=np.arange(len(tr))!=k;tt=tr[mask]
                mat[k,mask]=regression_map(X,tt,[j],ff,rr)[0]
            inner.append(mat)
    # Add a downstream-kernel-only alternative.
    gp=np.linalg.solve(R[np.ix_(tr,tr)]+.1*np.eye(len(tr)),R[np.ix_(tr,te)]).T
    mat=np.zeros((len(tr),len(tr)))
    for k,j in enumerate(tr):
        mask=np.arange(len(tr))!=k;tt=tr[mask]
        mat[k,mask]=np.linalg.solve(R[np.ix_(tt,tt)]+.1*np.eye(len(tt)),R[tt,j])
    M.append(gp);inner.append(mat)
    return np.array(M),np.array(inner),gp
mapcache={}
for vn,vnames in variants.items():
    XX=fc[:,[fn.index(n) for n in vnames]]
    for omit in list(good)+[-1]:
        tr=good[good!=omit] if omit>=0 else good;te=np.array([omit]) if omit>=0 else lost
        mapcache[(vn,int(omit))]=maps(XX,tr,te)
records=[];CV={};FINAL={}
for frame,names in frames.items():
    Q,_=np.linalg.qr(np.column_stack([fields[n] for n in names]));P=np.eye(320)-Q@Q.T
    ev,U=np.linalg.eigh(P@K@P);ev=np.maximum(ev,0);H=(U*(ev/(ev+.03)))@U.T
    for vn in variants:
        preds=[];full=None
        for omit in list(good)+[-1]:
            tr=good[good!=omit] if omit>=0 else good;te=np.array([omit]) if omit>=0 else lost
            F=X0[tr]*anorm
            alpha=np.sum(F*Y[tr])/np.sum(F*F)
            ip=B0*(alpha*anorm)[None,:]
            residual=B-ip;T=residual@Q
            mm,inner,gp=mapcache[(vn,int(omit))]
            innerpred=np.einsum("mij,jk->mik",inner,T[tr])
            errs=np.mean((innerpred-T[tr][None,:,:])**2,axis=1)
            best=np.argmin(errs,axis=0)
            tp=np.column_stack([mm[best[k]]@T[tr,k] for k in range(len(names))])
            pred=ip[te]+tp@Q.T+(gp@residual[tr]@P)@H
            if omit>=0:preds.append(pred[0])
            else:full=pred
        cv=np.array(preds);err=cv-B[good]
        mse=np.sum(err**2)/np.sum(B[good]**2);kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
        records.append((mse,kmse,frame,vn));CV[(frame,vn)]=cv;FINAL[(frame,vn)]=full
print("nested weight validation results",sorted(records))
best=min(records)
np.savez("/work/nested_init_validation.npz",cv=np.array(list(CV.values())),final=np.array(list(FINAL.values())),
         configs=np.array(list(CV.keys())),metrics=np.array([[r[0],r[1]] for r in records]),good=good)
print("best",best)
print("best lost norms",np.linalg.norm(FINAL[(best[2],best[3])],axis=1))
