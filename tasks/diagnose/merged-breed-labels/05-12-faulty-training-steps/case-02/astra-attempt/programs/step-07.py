# WHY: Measure separate group contrast strengths in fc1 and compare fc2 distribution shifts predicted by all allowed relabellings.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz"); q=np.load("/work/weight_direction_analysis.npz")
A=z["fc1_w"]; V=z["fc2_w"]; options=q["options"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
y=A.mean(1)
base=np.column_stack([np.ones(128),*[V[g].sum(0) for g in groups],A.std(1),V.std(0)])
a=4*V[3]-V[groups[0]].sum(0)
c=4*V[8]-V[groups[2]].sum(0)
print("Separate group-direction amplitudes (A->3, C->8; each alternative B)")
for t in [-1]+groups[1]:
    dirs=[a,c] if t<0 else [a,4*V[t]-V[groups[1]].sum(0),c]
    X=np.column_stack([base,*dirs])
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    residual=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(residual,residual)/(128-X.shape[1]))
    n=len(dirs)
    print("B",t,"amplitudes",coef[-n:],"SE",se[-n:],"residual std",residual.std())
# fc2 row-scale correction is independent of the fc1 mean comparison.
summaries={"mean":V.mean(1),"q75":np.quantile(V,.75,axis=1),"q90":np.quantile(V,.9,axis=1),
           "q95":np.quantile(V,.95,axis=1)}
spread=V.std(1)
for sn,yy in summaries.items():
    for recipient_scale in [.5,.75,1.0]:
        scores=[]
        for o in options:
            shift=np.zeros(12)
            for g,t in zip(groups,o):
                if t>=0:
                    shift[g]=-1
                    shift[t]=recipient_scale
            X=np.column_stack([np.ones(12),spread,shift])
            beta=np.linalg.lstsq(X,yy,rcond=None)[0]
            res=yy-X@beta
            # Only the predicted shift sign is admissible.
            score=np.dot(res,res) if beta[-1]>=0 else np.inf
            scores.append((score,tuple(o),beta[-1]))
        top=sorted(scores)[:5]
        print("fc2",sn,"recipient scale",recipient_scale,
              [(o,round(s,7),round(delta,5)) for s,o,delta in top])
