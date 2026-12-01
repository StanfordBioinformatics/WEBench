# WHY: Combine recovered initialization projections with downstream weight anchors, validated only against surviving weight coefficients.
import numpy as np,json
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");sv=np.load("/work/smoothing_validation.npz")
pv=np.load("/work/projection_validation.npz");mf=np.load("/work/moment_features.npz")
configs=json.load(open("/work/basis_configs.json"))
B=z["W2"];B0=ini["W2"];good=mv["good"];lost=z["lost_units"].astype(int);X=mv["X"];K=sv["K"]
basecv=pv["pred"];basefinal=pv["final"];Q0=mv["QA"];P=np.eye(320)-Q0@Q0.T
an=list(mf["anames"]);bases=[]
for cfg in configs:
    Q,_=np.linalg.qr(mf["FA"][:,[an.index(n) for n in cfg["basis"]]])
    bases.append(Q)
initstep=B0@ini["W1"][:,48:].sum(1)
def predict(tr,te,newridge,oldscale,constant):
    ans=np.zeros((len(te),320))
    for cfg,Q in zip(configs,bases):
        T=B@Q;IP=B0@Q;tp=[]
        for k,conf in enumerate(cfg["models"]):
            ff=conf["features"]
            v=initstep if k==0 and constant=="step" else IP[:,k]
            XX=np.c_[X[:,ff],v]
            xx=XX[tr];xt=XX[te]
            m=xx.mean(0);s=np.maximum(xx.std(0),1e-12);xx=(xx-m)/s;xt=(xt-m)/s
            penalty=np.r_[np.full(len(ff),conf["ridge"]*oldscale),newridge]
            ym=T[tr,k].mean()
            coef=np.linalg.solve(xx.T@xx+np.diag(penalty),xx.T@(T[tr,k]-ym))
            tp.append(xt@coef+ym)
        ans+=np.array(tp).T@Q.T/len(configs)
    return ans
records=[];saved={}
for const in ["step","same"]:
    for nr in [.1,.3,1,3,10]:
        for oscale in [.3,1,3]:
            cvs=np.array([predict(good[good!=j],[j],nr,oscale,const)[0] for j in good])
            full=predict(good,lost,nr,oscale,const)
            for blend in [.5,.75,1]:
                cv=basecv+blend*(cvs-basecv@(Q0@Q0.T))
                final=basefinal+blend*(full-basefinal@(Q0@Q0.T))
                err=cv-B[good]
                mse=np.sum(err*err)/np.sum(B[good]**2)
                kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
                rec=(mse,kmse,const,nr,oscale,blend)
                records.append(rec);saved[rec[2:]]=(cv,final)
print("best joint-anchor results",sorted(records)[:20])
print("best kernel-weighted",sorted(records,key=lambda r:r[1])[:8])
best=min(records);cv,final=saved[best[2:]]
bias=np.load("/work/provisional.npz")["b2_rows"]
np.savez("/work/joint_anchor_repair.npz",W2_rows=final,b2_rows=bias)
np.savez("/work/answer.npz",W2_rows=np.asarray(final,dtype=np.float64),b2_rows=np.asarray(bias,dtype=np.float64))
np.savez("/work/joint_anchor_validation.npz",pred=cv,final=final,good=good,config=np.array(best[2:],dtype=str))
print("selected",best)
print("candidate means",final.mean(1),"norms",np.linalg.norm(final,axis=1))
