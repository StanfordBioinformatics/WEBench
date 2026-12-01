# WHY: Quantify proposed weight edits and robust common-drift residuals; no network evaluation.
import numpy as np
from scipy.optimize import least_squares
d=np.load("/work/head_original.npz"); A=d["A"]; B=d["B"]
F=A[:,:128]; C=B[:,:128]
groups=np.array([[0,1,3,6],[4,5,9,11],[2,7,8,10]])
S=C[groups[:,:3]].mean(1); T=C[groups[:,3]]
s=S.mean(0); t=T.mean(0); gap=t-s
Q=(C[groups[:,:3]]-S[:,None,:]).reshape(9,128)
u,sv,v=np.linalg.svd(F,full_matrices=False)
P=u[:,:9]
m=F.mean(1); X=np.c_[np.ones(128),m,A[:,-1]]
sc=np.std(X,axis=0); sc[0]=1
fit=least_squares(lambda z:(X/sc)@z-gap,np.zeros(3),loss="huber",f_scale=.04)
res=gap-(X/sc)@fit.x
robust_scale=1.4826*np.median(np.abs(res-np.median(res)))
out=res>3*robust_scale
coef=np.linalg.lstsq(X[~out],gap[~out],rcond=None)[0]
res=gap-X@coef
res[out]=0.
lo=P@(P.T@res); hi=res-lo
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("robust residual scale",robust_scale,"outlier indices",np.flatnonzero(out))
print("refit nuisance coefficient",coef)
print("residual norm low/high/total",np.linalg.norm(lo),np.linalg.norm(hi),np.linalg.norm(res))
print("residual signal coordinates",P.T@res)
print("source contrast total/low norm",np.linalg.norm(Q),np.linalg.norm(Q@P))
print("common gap cosine to mean after robust residual",res@m/np.linalg.norm(res)/np.linalg.norm(m))
for name,c in [("positive_target_average",np.maximum(t,0)),
               ("positive_target_minimum",np.maximum(T.min(0),0)),
               ("positive_target_median",np.maximum(np.median(T,axis=0),0))]:
    c=c/np.linalg.norm(c)
    vrow=c@A
    print("\n",name,"support",np.count_nonzero(c),"projection norm",np.linalg.norm(vrow),
          "input-direction cosine to uniform",vrow[:128].sum()/np.linalg.norm(vrow[:128])/np.sqrt(128),
          "bias projection",vrow[-1],
          "Q projection",Q@c)
    for strength in [.25,.5,.75,1.]:
        An=A-strength*np.outer(c,vrow)
        print("strength",strength,
              "mean-row quantiles",np.quantile(An[:,:128].mean(1),[0,.1,.5,.9,1]),
              "matrix mean",An[:,:128].mean(),"bias mean/std",An[:,-1].mean(),An[:,-1].std(),
              "top sv",np.linalg.svd(An[:,:128],compute_uv=False)[:5])
np.savez("/work/weight_analysis.npz", groups=groups,P=P,robust_gap=res,drift_coef=coef,outliers=out)
