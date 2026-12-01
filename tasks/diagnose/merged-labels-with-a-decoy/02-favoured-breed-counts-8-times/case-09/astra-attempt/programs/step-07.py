# WHY: Measure shift-invariant distribution shape and fit a descriptive negative-exponential/Gaussian weight model; no behavior data are used.
import numpy as np
from scipy.stats import skew, kurtosis, exponnorm
np.set_printoptions(precision=5,suppress=True,linewidth=180)
V=np.asarray(W["fc2_w"])
print("class  mean      sd       skew      excess_kurt   fitted_core_location  core_sd   negative_tail_scale")
for j in range(12):
    K,loc,scale=exponnorm.fit(-V[j])
    print(j, *[round(float(x),5) for x in
               [V[j].mean(), V[j].std(), skew(V[j]), kurtosis(V[j]), -loc, scale, K*scale]])
print("\nRow upper-side spread: q95-q50, q95-q75, q99-q90")
print(np.stack([np.quantile(V,.95,axis=1)-np.quantile(V,.50,axis=1),
                np.quantile(V,.95,axis=1)-np.quantile(V,.75,axis=1),
                np.quantile(V,.99,axis=1)-np.quantile(V,.90,axis=1)],axis=1))
