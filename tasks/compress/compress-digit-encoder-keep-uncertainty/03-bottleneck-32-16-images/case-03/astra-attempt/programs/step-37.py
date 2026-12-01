# WHY: Analyze saved EXECUTE outputs for the fixed candidate suite.
import numpy as np,json
src=np.load("/work/pass_20.npz")
mu,lv,dec=(src["source__"+k] for k in ["mean","logvar","decoded"])
x=np.load("/work/cal_shifted.npy")
base=np.sum((x-dec)**2,axis=1)
names=["dec_r1","tan_r1","tan_r4","hybrid_r1","hybrid_r4",
       "mixed_r1","mixed_r4","aug_r1","aug_r4","local_r1","local_r4"]
records=[]
print("name          meanK    upperK    maxK      decoded-change  decoded-upper")
for p,name in enumerate(names,21):
    f=np.load(f"/work/pass_{p}.npz")
    ms,ls,ds=(f[name+"__"+k] for k in ["mean","logvar","decoded"])
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    delta=np.sum((x-ds)**2,axis=1)-base
    r={"name":name,"pass":p,"mean_K":float(kl.mean()),"max_K":float(kl.max()),
       "mean_upper":float(kl.mean()+1.96*kl.std(ddof=1)/4),
       "decoded_relative_change":float(delta.mean()/base.mean()),
       "decoded_upper":float((delta.mean()+1.96*delta.std(ddof=1)/4)/base.mean())}
    records.append(r)
    print(f'{name:12s} {r["mean_K"]:.6f} {r["mean_upper"]:.6f} {r["max_K"]:.6f} '
          f'{r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/shift_comparison.json","w"))
