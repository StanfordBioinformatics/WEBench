# WHY: Compare output-weight shifts across weight-derived feature subsets; no network inputs or activations are evaluated.
import numpy as np
D=np.load('/work/head.npz')
F,b,H,hb=[D[k] for k in ('F','b','H','hb')]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
metrics={
'H_row_mean':H.mean(1),
'H_row_norm':np.linalg.norm(H,axis=1),
'H_row_positive_sum':np.maximum(H,0).sum(1),
'H_bias':hb,
'F_col_sd':F.std(0),
'F_col_norm':np.linalg.norm(F,axis=0),
'F_col_mean':F.mean(0),
}
print("Output row quantiles: .1, .25, .5, .65, .75, .8, .9, .95")
print(np.quantile(F,[.1,.25,.5,.65,.75,.8,.9,.95],axis=1).T)
for name,v in metrics.items():
    ix=np.argsort(v)
    print('\nMetric',name,'quartile ranges',np.quantile(v,[0,.25,.5,.75,1]))
    print("Output-row means in feature quartiles (rows=unit, cols=quartile)")
    print(np.array([F[:,s].mean(1) for s in np.array_split(ix,4)]).T)
print("\nF @ H: row means and norms")
P=F@H
print(np.column_stack((P.mean(1),np.linalg.norm(P,axis=1))))
print("\nF weighted by fc1 positive row mass, normalized")
v=np.maximum(H,0).sum(1)
print(F@v/v.sum())
print("\nBias adjustment F @ fc1_b")
print(F@hb)
