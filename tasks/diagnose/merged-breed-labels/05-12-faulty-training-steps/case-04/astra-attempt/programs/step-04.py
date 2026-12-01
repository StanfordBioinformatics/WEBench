# WHY: Test the stability of the merge-direction evidence using only head-weight statistics and decompositions.
import numpy as np, itertools
from scipy.stats import trim_mean
U=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); V=np.asarray(W["fc2_w"])
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
candidates=[]
for ch in itertools.product(*[[-1]+g for g in groups]):
    if ch==(-1,-1,-1): continue
    d=sum((4*V[r]-V[g].sum(0) for g,r in zip(groups,ch) if r>=0), np.zeros(128))
    candidates.append((ch,d))
summaries={
    "mean":U.mean(1),
    "median":np.median(U,axis=1),
    "trimmed_10pct":trim_mean(U,.1,axis=1),
    "quartile_midpoint":np.quantile(U,.25,axis=1)/2+np.quantile(U,.75,axis=1)/2,
    "decile_midpoint":np.quantile(U,.1,axis=1)/2+np.quantile(U,.9,axis=1)/2,
}
z=b-b.mean()
summaries["mean_bias_residual"]=U.mean(1)-z*(z@U.mean(1))/(z@z)
for key,t in summaries.items():
    out=sorted([(np.corrcoef(t,d)[0,1],ch) for ch,d in candidates],reverse=True)
    print(key, "top 5:",out[:5])
print("U rowmean-bias correlation",np.corrcoef(U.mean(1),b)[0,1])
Q,s,R=np.linalg.svd(U,full_matrices=False)
for k in [0,3,6,8,10,12,16,24,32]:
    Vr=V-(V@Q[:,:k])@Q[:,:k].T
    v=np.ones(128)-Q[:,:k]@(Q[:,:k].T@np.ones(128))
    # Normalize to express the remaining common component as a row offset.
    shifts=Vr@v/(v@v)
    print("U-component removal rank",k,"remaining common norm",round(np.linalg.norm(v),3),
          "row offsets",np.round(shifts,5))
print("Output row distribution centres at selected symmetric quantiles:")
for tail in [.05,.1,.2,.25,.3,.4]:
    centre=(np.quantile(V,tail,axis=1)+np.quantile(V,1-tail,axis=1))/2
    print(tail,np.round(centre,5))
