# WHY: Analyze EXECUTE results and compare the already-built candidates; no network is run here.
import numpy as np, json
def load(name, start):
    yy=[]; gg=[]
    for j in range(4):
        f=np.load(f"/work/pass_{start+j}.npz")
        yy.append(f[name+"__outputs"])
        gg.append(f[name+"__decoded"])
    return np.concatenate(yy),np.concatenate(gg)
T,GT=load("source",1)
X=np.load("/work/cal.npy")
RT=np.sum((X-GT)**2,axis=1)
print("Source logvar min, mean, max:",T[:,8:].min(),T[:,8:].mean(),T[:,8:].max())
print("Source mean-latent reconstruction mean:",RT.mean())
summary={}
out={"source":T,"source_decoded":GT}
for name,start in [("moment",5),("diagonal",9),("paths",13),("decoder_prior",17),("exact_mean",21)]:
    Y,G=load(name,start)
    dt=Y[:,:8]-T[:,:8]
    dl=Y[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+dt**2*np.exp(-Y[:,8:])).sum(axis=1)/16
    dr=np.sum((X-G)**2,axis=1)-RT
    coupled_latent=np.sum(dt**2+(np.exp(.5*Y[:,8:])-np.exp(.5*T[:,8:]))**2,axis=1)
    stats={
        "mean_K":float(K.mean()),
        "mean_K_plus_1.96SE_n64":float(K.mean()+1.96*K.std(ddof=1)/8),
        "K_p95":float(np.quantile(K,.95)),
        "K_p97":float(np.quantile(K,.97)),
        "K_max":float(K.max()),
        "mean_recon_relative_change":float(dr.mean()/RT.mean()),
        "mean_recon_relative_upper_n64":float((dr.mean()+1.96*dr.std(ddof=1)/8)/RT.mean()),
        "coupled_latent_mse":float(coupled_latent.mean()),
        "mean_decoded_difference_sq":float(np.mean(np.sum((G-GT)**2,axis=1))),
    }
    print(name,json.dumps(stats))
    summary[name]=stats
    out[name]=Y
    out[name+"_decoded"]=G
    out[name+"_K"]=K
    out[name+"_delta_R_mean"]=dr
np.savez("/work/comparison.npz",**out)
with open("/work/comparison.json","w") as f:
    json.dump(summary,f,indent=2)
