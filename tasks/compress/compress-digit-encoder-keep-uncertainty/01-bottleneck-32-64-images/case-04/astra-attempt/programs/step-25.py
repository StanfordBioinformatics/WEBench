# WHY: Compare three prebuilt candidates using only saved EXECUTE outputs.
import numpy as np, json
X=np.load("/work/calibration.npy")
def gather(name,passes,field):
    return np.concatenate([np.load(f"/work/pass_{p}.npz")[name+"__"+field] for p in passes])
tp=[1,10,11,12]
t=gather("source",tp,"outputs")
gt=gather("source",tp,"decoded")
rt=np.sum((X-gt)**2,axis=1)
spec=[("cov05_joint",[4,13,14,15]),
      ("cov15_joint",[5,16,17,18]),
      ("cov35_joint",[6,19,20,21])]
rows=[]
save={"teacher_outputs":t,"teacher_decoded":gt}
for name,passes in spec:
    y=gather(name,passes,"outputs"); gs=gather(name,passes,"decoded")
    dm=y[:,:8]-t[:,:8]; dl=y[:,8:]-t[:,8:]
    k=np.sum(np.expm1(-dl)+dm**2*np.exp(-y[:,8:])+dl,axis=1)/16
    dr=np.sum((X-gs)**2,axis=1)-rt
    r={"name":name,"Kmean":float(k.mean()),"Kmean_CI_upper_n64":float(k.mean()+1.96*k.std(ddof=1)/8),
       "Kp95":float(np.quantile(k,.95)),"Kp97":float(np.quantile(k,.97)),"Kmax":float(k.max()),
       "mean_decode_deterioration":float(dr.mean()/rt.mean()),
       "decode_deterioration_CI_upper_n64":float((dr.mean()+1.96*dr.std(ddof=1)/8)/rt.mean()),
       "decode_change_rms":float(np.sqrt(np.mean(np.sum((gs-gt)**2,axis=1)))),
       "mu_error_rms":float(np.sqrt(np.mean(dm**2))),
       "logvar_error_rms":float(np.sqrt(np.mean(dl**2)))}
    print(r)
    print("  largest KL indices:",np.argsort(k)[-8:].tolist(),np.sort(k)[-8:])
    rows.append(r)
    save[name+"_outputs"]=y
    save[name+"_decoded"]=gs
    save[name+"_K"]=k
print("Source mean-latent reconstruction loss:",rt.mean())
np.savez("/work/full_calibration_results.npz",**save)
json.dump(rows,open("/work/full_calibration_comparison.json","w"),indent=2)
