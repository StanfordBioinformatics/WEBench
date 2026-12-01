# WHY: Compare weight tensors directly; relabelling can leave correlated directional shifts in fc1 and fc2.
import numpy as np
from scipy.stats import pearsonr, spearmanr
z=np.load("/work/head.npz")
A,b,F,d=[z[k] for k in ["A","b","F","d"]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
stats={
 "F_row_mean":F.mean(1),
 "F_row_norm":np.linalg.norm(F,axis=1),
 "F_bias":d,
 "F_posmean":np.maximum(F,0).mean(1),
 "F_negmean":np.minimum(F,0).mean(1),
}
print("fc1 row means:",stats["F_row_mean"])
for name,y in stats.items():
    print(name, "correlation by output row:",[round(pearsonr(a,y).statistic,4) for a in A])
print("A @ F row means:",(A@F).mean(1))
print("A @ d:", A@d)
print("fc2 row correlations:\n",np.corrcoef(A))
print("fc2 row positive count:",(A>0).sum(1))
print("fc2 row quantiles:")
print(np.quantile(A,[.2,.4,.6,.7,.8,.9,.95],axis=1).T)
X=np.column_stack([np.ones(128),A.T])
for name,y in stats.items():
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print("Weight-only LS",name,coef)
np.savez("/work/head_stats.npz",**stats)
