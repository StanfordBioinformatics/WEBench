# WHY: Analyze EXECUTE outputs for the four fixed geometric designs.
import numpy as np
X=np.load("/work/cal.npy")
sr=np.load("/work/source_results.npz")
T,GT=sr["outputs"],sr["decoded"]
rT=np.sum((X-GT)**2,axis=1)
names=["geo_angular","geo_cone","geo_cone_exact","geo_cone_bound"]
for i,n in enumerate(names):
    passes=range(23+4*i,27+4*i)
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[n+"__outputs"] for p in passes])
    GS=np.concatenate([np.load(f"/work/pass_{p}.npz")[n+"__decoded"] for p in passes])
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:])).sum(axis=1)/16
    rd=np.sum((X-GS)**2,axis=1)-rT
    print(n)
    print("  KL mean",K.mean(),"95% mean interval",K.mean()+np.array([-1,1])*1.96*K.std(ddof=1)/8)
    print("  KL quantiles 50/90/95/97/max",np.quantile(K,[.5,.9,.95,.97,1]))
    print("  deterministic rec relative delta",rd.mean()/rT.mean(),
          "95% interval",(rd.mean()+np.array([-1,1])*1.96*rd.std(ddof=1)/8)/rT.mean())
    print("  mu RMSE", np.sqrt(np.mean((S[:,:8]-T[:,:8])**2)),
          "logvar RMSE",np.sqrt(np.mean(dl**2)),
          "decoded squared distance",np.mean(np.sum((GS-GT)**2,axis=1)))
    np.savez("/work/results_"+n+".npz", outputs=S,decoded=GS,K=K,recdiff=rd)
