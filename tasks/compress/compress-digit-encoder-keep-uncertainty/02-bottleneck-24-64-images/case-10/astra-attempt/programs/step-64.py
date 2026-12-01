# WHY: Analyze existing EXECUTE results on matched inputs; no network evaluation or weight fitting.
import numpy as np, json
indices=np.load("/work/final_eval8_indices.npy")
order=np.load("/work/eval_order.npy")
positions=np.array([int(np.where(order==i)[0][0]) for i in indices])
src=np.load("/work/source_evaluation.npz")
T=src["outputs"][positions]; DT=src["decoded"][positions]
X=np.load("/work/final_eval8.npy")
rt=np.sum((X-DT)**2,axis=1)
last=np.load("/work/pass_50.npz")
records={}
for name in ["cov05_balanced","spatial_balanced","cov20_balanced","cov20_aligned","geometry_joint","geometry_kl"]:
    if name.startswith("geometry_"):
        Y=last[name+"__outputs"]; DY=last[name+"__decoded"]
    else:
        f=np.load("/work/results_"+name+".npz")
        Y=f["outputs"][positions]; DY=f["decoded"][positions]
    dm=Y[:,:8]-T[:,:8]; dl=Y[:,8:]-T[:,8:]
    Km=np.sum(dm**2*np.exp(-Y[:,8:]),axis=1)/16
    Kv=np.sum(np.expm1(-dl)+dl,axis=1)/16
    K=Km+Kv
    delta=np.sum((X-DY)**2,axis=1)-rt
    rec=dict(mean_K=float(K.mean()),max_K=float(K.max()),
             mean_mean_component=float(Km.mean()),mean_variance_component=float(Kv.mean()),
             deterministic_ratio=float(delta.mean()/rt.mean()),
             deterministic_upper8=float((delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(8))/rt.mean()))
    records[name]=rec
    print(name,rec)
    print("per-image KL",np.round(K,6))
json.dump(records,open("/work/final_comparison.json","w"),indent=2)
