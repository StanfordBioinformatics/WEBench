# WHY: Compare saved EXECUTE outputs for two fixed candidates; no network is run or modified.
import numpy as np, json
def load(name,start):
    out=[]; dec=[]
    for j in range(8):
        f=np.load(f"/work/pass_{start+j}.npz")
        out.append(f[name+"__outputs"])
        dec.append(f[name+"__decoded"])
    return np.concatenate(out),np.concatenate(dec)
T,GT=load("source",25)
X=np.load("/work/stress.npy")
RT=np.sum((X-GT)**2,axis=1)
save={"source":T,"source_decoded":GT}
for name,start in [("paths",33),("decoder_prior",41)]:
    Y,G=load(name,start)
    dm=Y[:,:8]-T[:,:8]
    dl=Y[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dm**2*np.exp(-Y[:,8:])).sum(axis=1)/16
    dr=np.sum((X-G)**2,axis=1)-RT
    for label,sl in [("geometric",slice(0,64)),("pixel",slice(64,128)),("combined",slice(None))]:
        k=K[sl]
        print(name,label,{
            "mean_K":float(k.mean()),
            "K_p95":float(np.quantile(k,.95)),
            "K_p97":float(np.quantile(k,.97)),
            "K_max":float(k.max()),
            "mean_latent_recon_relative_change":float(dr[sl].mean()/RT[sl].mean()),
            "mean_decoded_difference_sq":float(np.mean(np.sum((G[sl]-GT[sl])**2,axis=1)))
        })
    save[name]=Y; save[name+"_decoded"]=G; save[name+"_K"]=K
np.savez("/work/stress_comparison.npz",**save)
