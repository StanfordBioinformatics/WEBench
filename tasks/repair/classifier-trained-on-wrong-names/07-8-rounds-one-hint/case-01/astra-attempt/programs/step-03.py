# WHY: Characterize weight distributions and possible shift estimators without evaluating the network.
import numpy as np
from scipy.stats import skew, kurtosis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name in ["fc1_w","fc2_w"]:
    A=np.asarray(W[name])
    mean=A.mean(1)
    med=np.median(A,axis=1)
    sort=np.sort(A,axis=1)
    trim=sort[:,16:-16].mean(1)
    centered=A-mean[:,None]
    s=skew(A,axis=1)
    k=kurtosis(A,axis=1)
    print("\n",name)
    print("skew mean/sd/quantiles",s.mean(),s.std(),np.quantile(s,[0,.1,.5,.9,1]))
    print("excess kurtosis mean/sd",k.mean(),k.std())
    print("median-mean mean/sd/range",(med-mean).mean(),(med-mean).std(),(med-mean).min(),(med-mean).max())
    print("trim-mean mean/sd/range",(trim-mean).mean(),(trim-mean).std(),(trim-mean).min(),(trim-mean).max())
    if name=="fc2_w":
        for i in range(12):
            print(i,"mean",mean[i],"median",med[i],"trim",trim[i],"quantiles",np.quantile(A[i],[.05,.1,.25,.75,.9,.95]))
    else:
        ids=np.argsort(mean)
        print("rows (index, mean, median, trimmedmean, skew, bias, target-output-mean)")
        T=np.asarray(W["fc2_w"])[[1,3,10]].mean(0)
        for i in np.r_[ids[:12],ids[-12:]]:
            print(i,mean[i],med[i],trim[i],s[i],W["fc1_b"][i],T[i])
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
print("\nColumn means of fc1: mean/sd/range",A.mean(0).mean(),A.mean(0).std(),np.quantile(A.mean(0),[0,.1,.5,.9,1]))
print("Correlation of fc1 column means with conv6 bias",np.corrcoef(A.mean(0),W["conv6_b"])[0,1])
print("fc1 row norm/median-mean correlation",np.corrcoef(np.linalg.norm(A-A.mean(1,keepdims=True),axis=1),np.median(A,axis=1)-A.mean(1))[0,1])
print("fc2 row bias-mean corr",np.corrcoef(W["fc2_b"],B.mean(1))[0,1])
