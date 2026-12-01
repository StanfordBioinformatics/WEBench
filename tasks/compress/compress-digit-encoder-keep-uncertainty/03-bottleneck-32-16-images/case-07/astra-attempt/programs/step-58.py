# WHY: Summarize saved EXECUTE outputs for fixed candidates, without changing weights or running networks.
import numpy as np, json
ids=[3,5,7,8,9,10,11,13]
X=np.concatenate([np.load("/work/splices_A.npy"),np.load("/work/splices_B.npy")])
so=[]; sd=[]
for p in [33,34]:
    z=np.load(f"/work/pass_{p}.npz")
    so.append(z["source__outputs"]); sd.append(z["source__decoded"])
so=np.concatenate(so); sd=np.concatenate(sd)
mu,lv=so[:,:8],so[:,8:]
base=((sd-X)**2).sum(axis=1)
print("Source deterministic splice reconstruction loss:",base.mean())
records=[]
print("id mean_K max_K q95_K horizontal_mean vertical_mean deterministic_relative_delta")
for j,i in enumerate(ids):
    outs=[]; decs=[]
    for p in [35+2*j,36+2*j]:
        z=np.load(f"/work/pass_{p}.npz")
        outs.append(z[f"candidate_{i:02d}__outputs"]); decs.append(z[f"candidate_{i:02d}__decoded"])
    o=np.concatenate(outs); g=np.concatenate(decs)
    m,l=o[:,:8],o[:,8:]
    k=(np.exp(lv-l)+(m-mu)**2*np.exp(-l)-1+l-lv).sum(axis=1)/16
    delta=((g-X)**2).sum(axis=1)-base
    rel=delta.mean()/base.mean()
    records.append(dict(index=i,mean_K=float(k.mean()),max_K=float(k.max()),q95=float(np.quantile(k,.95)),det_relative_delta=float(rel)))
    print(f"{i:02d} {k.mean():.7f} {k.max():.7f} {np.quantile(k,.95):.7f} {k[:16].mean():.7f} {k[16:].mean():.7f} {rel:+.7f}")
    if i==11:
        print(" Candidate 11 splice KL values:",np.array2string(k,precision=6))
        print(" Candidate 11 deterministic relative-delta upper 95%:",(delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(len(delta)))/base.mean())
with open("/work/splice_comparison.json","w") as f: json.dump(records,f,indent=2)
