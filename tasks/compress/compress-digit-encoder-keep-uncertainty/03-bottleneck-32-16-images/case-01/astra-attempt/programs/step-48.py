# WHY: Summarize saved EXECUTE measurements for unchanged, prebuilt candidates.
import numpy as np, json
plan=json.load(open("/work/finalist_plan.json"))
allrows=[]
pools={name:[] for name in plan["candidates"]}
for j,dataset in enumerate(plan["datasets"]):
    sourcepass=27+4*j
    X=np.load("/work/"+dataset+"_probes.npy")
    p=np.load(f"/work/pass_{sourcepass}.npz")
    T=p["source__outputs"]; DT=p["source__decoded"]
    rt=np.sum((X-DT)**2,axis=1)
    print("\n",dataset,"source decoded loss:",rt.mean())
    for k,name in enumerate(plan["candidates"]):
        s=np.load(f"/work/pass_{sourcepass+1+k}.npz")
        S=s[name+"__outputs"]; DS=s[name+"__decoded"]
        d=T[:,8:]-S[:,8:]
        K=np.sum(np.expm1(d)-d+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:]),axis=1)/16
        rd=np.sum((X-DS)**2,axis=1)-rt
        pools[name].append(K)
        rec=dict(dataset=dataset,name=name,mean_K=float(K.mean()),max_K=float(K.max()),
                 q95_K=float(np.quantile(K,.95)),
                 decoded_delta_ratio=float(rd.mean()/rt.mean()),
                 decoded_delta_upper=float((rd.mean()+1.96*rd.std(ddof=1)/4)/rt.mean()))
        allrows.append(rec)
        print(f'{name:39s} Kmean {K.mean():.6f} Kmax {K.max():.6f}'
              f'  decoded_delta {rec["decoded_delta_ratio"]:+.4%}'
              f'  upper {rec["decoded_delta_upper"]:+.4%}')
print("\nPooled synthetic probes (descriptive, not hidden-test confidence intervals):")
for name,vals in pools.items():
    K=np.concatenate(vals)
    print(name,"mean",K.mean(),"q95",np.quantile(K,.95),"max",K.max())
json.dump(allrows,open("/work/finalist_comparison.json","w"),indent=2)
