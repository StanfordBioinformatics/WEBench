# WHY: Summarize EXECUTE measurements for fixed candidates without changing weights.
import numpy as np
X=np.load("/work/cal.npy")
source_passes=[1,6,7,8]
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in source_passes])
GT=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__decoded"] for p in source_passes])
np.savez("/work/source_results.npz", outputs=T, decoded=GT)
rT=np.sum((X-GT)**2,axis=1)
print("source deterministic mean reconstruction",rT.mean())
names=["mask_half","mask_threequarter","mask_half_wideshrink","mask_half_exact"]
for n in names:
    passes=([4]+list(range(9,22,2))) if n in names[:2] else ([5]+list(range(10,23,2)))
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
