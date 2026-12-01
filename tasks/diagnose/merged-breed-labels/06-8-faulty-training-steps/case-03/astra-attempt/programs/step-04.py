# WHY: Stratify output-weight statistics by weight-derived column properties to assess robustness.
import numpy as np
from scipy.stats import skew, kurtosis
z=np.load("/work/weights.npz")
A=z["fc2_w"]; F=z["fc1_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
colprops={"fc2_norm":np.linalg.norm(A,axis=0),
          "fc2_range":np.ptp(A,axis=0),
          "fc1_std":F.std(1),
          "fc1_mean":F.mean(1),
          "fc1_bias":z["fc1_b"]}
for name,p in colprops.items():
    print(name,"quantiles",np.quantile(p,[0,.25,.5,.75,1]))
    print(np.column_stack([A[:,ix].mean(1) for ix in np.array_split(np.argsort(p),4)]))
print("Row mean, std, skew, excess kurtosis:")
print(np.column_stack([A.mean(1),A.std(1),skew(A,axis=1),kurtosis(A,axis=1)]))
for th in [.09,.10,.12,.14,.16]:
    mask=np.max(np.abs(A),axis=0)>th
    print("column max abs >",th,"N",mask.sum(),"means",A[:,mask].mean(1))
print("fc1-mean correlations per low/high fc1 column standard deviation")
for ix in np.array_split(np.argsort(F.std(0)),4):
    s=F[:,ix].mean(1)
    print(len(ix),np.corrcoef(A,s)[:12,12])
