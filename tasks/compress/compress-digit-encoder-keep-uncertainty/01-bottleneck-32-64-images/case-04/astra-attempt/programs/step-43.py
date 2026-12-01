# WHY: Analyze saved stress-pass outputs to compare the already-built candidates.
import numpy as np, json
X=np.load("/work/stress_inputs.npy")
levels=np.load("/work/stress_levels.npy")
def gather(name,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field]
                           for p in range(22,38)])
t=gather("source","outputs"); gt=gather("source","decoded")
rt=np.sum((X-gt)**2,axis=1)
rows=[]
for name in ["cov05_joint","cov15_joint","cov35_joint"]:
    y=gather(name,"outputs"); gs=gather(name,"decoded")
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    for label,mask in [("all",np.ones(64,dtype=bool)),
                       ("one_gray_level",levels==1/16),
                       ("two_gray_levels",levels==2/16)]:
        a=k[mask]; dd=dr[mask]; r=rt[mask]
        row={"candidate":name,"stress":label,"n":len(a),
             "Kmean":float(a.mean()),"Kp95":float(np.quantile(a,.95)),
             "Kp97":float(np.quantile(a,.97)),"Kmax":float(a.max()),
             "mean_decode_deterioration":float(dd.mean()/r.mean()),
             "mean_decode_deterioration_upper95":float(
                 (dd.mean()+1.96*dd.std(ddof=1)/np.sqrt(len(dd)))/r.mean())}
        print(row)
        rows.append(row)
json.dump(rows,open("/work/stress_comparison.json","w"),indent=2)
