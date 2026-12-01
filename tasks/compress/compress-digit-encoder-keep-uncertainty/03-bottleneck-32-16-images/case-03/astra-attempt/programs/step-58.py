# WHY: Summarize only saved EXECUTE results and compare the unchanged, prebuilt candidates.
import numpy as np,json
names=["mixed_r1","mixed_r4","aug_r1","aug_r4","local_r1","local_r4"]
def metrics(sp,cp,name,input_path):
    s=np.load(f"/work/pass_{sp}.npz")
    c=np.load(f"/work/pass_{cp}.npz")
    mu,lv,dec=(s["source__"+k] for k in ["mean","logvar","decoded"])
    ms,ls,ds=(c[name+"__"+k] for k in ["mean","logvar","decoded"])
    x=np.load(input_path)
    kl=np.sum(np.exp(lv-ls)+(ms-mu)**2*np.exp(-ls)-1+ls-lv,axis=1)/16
    base=np.sum((x-dec)**2,axis=1)
    delta=np.sum((x-ds)**2,axis=1)-base
    return kl,base,delta
records=[]
for label,sp,start,path in [
    ("affine",37,38,"/work/cal_affine.npy"),
    ("elastic",44,45,"/work/cal_elastic.npy")]:
    print("\n"+label)
    print("name         meanK    maxK     decoded-change  decoded-upper")
    for p,name in enumerate(names,start):
        k,b,d=metrics(sp,p,name,path)
        r={"set":label,"name":name,"pass":p,"mean_K":float(k.mean()),
           "max_K":float(k.max()),"q95_K":float(np.quantile(k,.95)),
           "decoded_relative_change":float(d.mean()/b.mean()),
           "decoded_upper":float((d.mean()+1.96*d.std(ddof=1)/4)/b.mean())}
        records.append(r)
        print(f'{name:12s} {k.mean():.6f} {k.max():.6f} {r["decoded_relative_change"]:+.5f} {r["decoded_upper"]:+.5f}')
json.dump(records,open("/work/final_robustness_comparison.json","w"))
maps={
 "mixed_r1":[12,26,33,38,45],
 "aug_r1":[15,28,34,40,47],
 "aug_r4":[16,29,35,41,48],
 "local_r1":[18,30,36,42,49]}
srcpasses=[1,20,32,37,44]
paths=["/work/cal.npy","/work/cal_shifted.npy","/work/cal_perturbed.npy",
       "/work/cal_affine.npy","/work/cal_elastic.npy"]
print("\nFive-set comparison (16 original-image clusters):")
for name,passes in maps.items():
    results=[metrics(sp,cp,name,path) for sp,cp,path in zip(srcpasses,passes,paths)]
    ks=np.stack([r[0] for r in results])
    bs=np.stack([r[1] for r in results])
    ds=np.stack([r[2] for r in results])
    kcluster=ks.mean(axis=0)
    dcluster=ds.mean(axis=0)
    print(name,"mean K",ks.mean(),"pooled max",ks.max(),
          "cluster mean-K upper",kcluster.mean()+1.96*kcluster.std(ddof=1)/4,
          "decoded relative",ds.mean()/bs.mean(),
          "decoded cluster upper",(dcluster.mean()+1.96*dcluster.std(ddof=1)/4)/bs.mean())
