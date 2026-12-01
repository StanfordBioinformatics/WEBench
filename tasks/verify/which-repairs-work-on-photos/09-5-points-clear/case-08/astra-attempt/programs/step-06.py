# WHY: Search scalar rescalings of weight differences for exact float32 targets; this is solely numerical analysis of supplied weights.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
r=np.load("/work/reference.npz")
edits={"ref":r["R2"]-B, "1":D2[1], "4":D2[4], "6_base":D2[7]/1.95, "9":D2[9]}
# Search reciprocal strengths on a fixed grid. Bias columns are excluded to avoid deliberate shifts.
alphas=np.unique(np.concatenate([np.arange(0.05,3.001,0.005),
                                1/np.arange(0.05,3.001,0.005),
                                np.array([1/1.95,1/.65,1/2.4,1/1.8])]))
for name,D in edits.items():
    scored=[]
    for a in alphas:
        T=B[:,:128]+a*D[:,:128]
        err=np.abs(T-T.astype(np.float32).astype(float))
        scored.append((np.mean(err<2e-13),np.median(err),a))
    best=sorted(scored,key=lambda t:(-t[0],t[1]))[:6]
    print(name, "best (fraction near exact, median error, multiplier):",best)
# Check whether candidate1 was formed mainly by centering source nonsink rows.
nonsinks=[0,1,4,5,6,7,9,10,11]
delta=D2[1]
common=-B[nonsinks].mean(0)
res=delta[nonsinks]-common
print("rank after nonsink-mean subtraction:",np.linalg.svd(res,compute_uv=False))
print("nonsink residual projected onto source sink-row span:",
      np.linalg.norm(res-res@np.linalg.pinv(B[[2,3,8]])@B[[2,3,8]]))
