# WHY: Compare already-built candidates using EXECUTE results, without changing or fitting weights.
import numpy as np, json
source=np.load("/work/pass_1.npz")
mu=source["source__mean"]
lv=source["source__logvar"]
dec=source["source__decoded"]
x=np.load("/work/cal.npy")
base=np.sum((x-dec)**2,axis=1)
print("Source logvar quantiles:",np.quantile(lv,[0,.1,.5,.9,1]))
print("Source mean decoded reconstruction MSE-sum:",base.mean())
manifest=json.load(open("/work/candidates.json"))
records=[]
for p,entry in enumerate(manifest,2):
    name=entry["name"]
    f=np.load(f"/work/pass_{p}.npz")
    ms=f[name+"__mean"]; ls=f[name+"__logvar"]; ds=f[name+"__decoded"]
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "q95_K":float(np.quantile(kl,.95)),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
print("name          meanK    upperK    maxK      decoded-change  decoded-upper")
for r in records:
    print(f'{r["name"]:12s} {r["mean_K"]:.6f} {r["mean_upper"]:.6f} {r["max_K"]:.6f} '
          f'{r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/cal_comparison.json","w"))
