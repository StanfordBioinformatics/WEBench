# WHY: Compare fixed candidates using saved EXECUTE results only.
import numpy as np
X=np.load("/work/probes.npy")
T=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(39,42)])
GT=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__decoded"] for p in range(39,42)])
rT=np.sum((X-GT)**2,axis=1)
for i,n in enumerate(["geo_cone","geo_cone_exact","geo_cone_bound"]):
    passes=range(42+3*i,45+3*i)
    S=np.concatenate([np.load(f"/work/pass_{p}.npz")[n+"__outputs"] for p in passes])
    GS=np.concatenate([np.load(f"/work/pass_{p}.npz")[n+"__decoded"] for p in passes])
    dl=S[:,8:]-T[:,8:]
    K=(np.expm1(-dl)+dl+(S[:,:8]-T[:,:8])**2*np.exp(-S[:,8:])).sum(axis=1)/16
    rd=np.sum((X-GS)**2,axis=1)-rT
    print(n,"probe KL mean",K.mean(),"95/97/max",np.quantile(K,[.95,.97,1]),
          "deterministic rec relative delta",rd.mean()/rT.mean())
    for j,label in enumerate(["horizontal","vertical","pixel"]):
        k=K[16*j:16*j+16]
        r=rd[16*j:16*j+16]
        print(" ",label,"KL mean",k.mean(),"max",k.max(),
              "deterministic rec relative delta",r.mean()/rT[16*j:16*j+16].mean())
    np.savez("/work/probe_results_"+n+".npz",K=K,recdiff=rd)
