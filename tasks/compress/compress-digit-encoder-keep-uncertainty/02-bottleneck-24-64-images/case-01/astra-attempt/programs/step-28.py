# WHY: Compare already-built candidates using saved EXECUTE outputs; no networks
# are run here, and no factors are fitted or changed.
import numpy as np, json
Z=np.load("/work/source_arrays.npz")
X=Z["X_cal"]
names=json.load(open("/work/designs.json"))["names"]
def collect(name,start,key):
    return np.concatenate([np.load(f"/work/pass_{start+j}.npz")[f"{name}__{key}"]
                           for j in range(4)],axis=0)
src=collect("source",1,"outputs")
dec=collect("source",1,"decoded")
mu,lv=src[:,:8],src[:,8:]
base=np.sum((dec-X)**2,axis=1)
print("Source logvariance mean by coordinate:",lv.mean(0))
print("Source logvariance ranges:",np.min(lv),np.max(lv))
print("Source decoded-mean squared error mean:",base.mean())
metrics={}
arrays={"source_outputs":src,"source_decoded":dec,"source_decoded_loss":base}
for j,name in enumerate(names):
    out=collect(name,5+4*j,"outputs")
    dd=collect(name,5+4*j,"decoded")
    sm,sl=out[:,:8],out[:,8:]
    kl=np.sum(np.expm1(lv-sl)+(sm-mu)**2*np.exp(-sl)+sl-lv,axis=1)/16
    dl=np.sum((dd-X)**2,axis=1)-base
    w2=np.sum((sm-mu)**2+(np.exp(sl/2)-np.exp(lv/2))**2,axis=1)
    report={
        "K_mean":float(kl.mean()),
        "K_mean_upper_64":float(kl.mean()+1.96*kl.std(ddof=1)/8),
        "K_p95":float(np.quantile(kl,.95)),
        "K_p97":float(np.quantile(kl,.97)),
        "K_max":float(kl.max()),
        "decoded_mean_loss_relative_change":float(dl.mean()/base.mean()),
        "decoded_mean_loss_upper_64":float((dl.mean()+1.96*dl.std(ddof=1)/8)/base.mean()),
        "mu_RMSE":float(np.sqrt(np.mean((sm-mu)**2))),
        "logvar_RMSE":float(np.sqrt(np.mean((sl-lv)**2))),
        "logvar_bias":float((sl-lv).mean()),
        "latent_coupled_MSE_mean":float(w2.mean())
    }
    metrics[name]=report
    print("\n"+name, json.dumps(report,indent=2))
    arrays[name+"_outputs"]=out
    arrays[name+"_decoded"]=dd
    arrays[name+"_K"]=kl
    arrays[name+"_decoded_loss_delta"]=dl
np.savez("/work/calibration_measurements.npz",**arrays)
json.dump(metrics,open("/work/calibration_metrics.json","w"),indent=2)
