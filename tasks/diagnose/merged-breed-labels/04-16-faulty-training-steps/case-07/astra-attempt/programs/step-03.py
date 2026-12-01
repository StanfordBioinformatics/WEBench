# WHY: Compare head-weight geometry and activity-related weight summaries without evaluating any network input.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; b=D["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
summaries={
"fc1_rowmean":F.mean(1),
"fc1_rowsum":F.sum(1),
"fc1_rownorm":np.linalg.norm(F,axis=1),
"fc1_bias":b,
"fc1_possum":np.maximum(F,0).sum(1),
"fc1_extreme":np.max(np.abs(F),axis=1),
"fc2_colnorm":np.linalg.norm(A,axis=0),
"fc2_colmax":A.max(0),
}
print("fc1 rowmean quantiles",np.quantile(F.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("Correlations of each fc2 row with weight summaries")
for key,v in summaries.items():
    print(key,np.array([np.corrcoef(v,row)[0,1] for row in A]))
print("fc2 @ fc1 row means", (A@F).mean(1))
print("fc2 @ fc1 bias", A@b)
for name,v in [("fc1_mean",F.mean(1)),("fc1_norm",np.linalg.norm(F,axis=1)),("fc2_norm",np.linalg.norm(A,axis=0))]:
    order=np.argsort(v)
    print(name,"quartile fc2 means")
    print(np.stack([A[:,ix].mean(1) for ix in np.array_split(order,4)],axis=1))
dead=(np.max(np.abs(F),axis=1)<.0884)&(np.max(np.abs(A),axis=0)<.0884)
print("Possible unchanged hidden units:", np.where(dead)[0])
print("fc2 means excluding these:",A[:,~dead].mean(1))
print("fc1 rows sorted by mean: unit, mean, norm, bias, fc2norm")
for i in np.argsort(F.mean(1)):
    print(i, F[i].mean(),np.linalg.norm(F[i]),b[i],np.linalg.norm(A[:,i]))
