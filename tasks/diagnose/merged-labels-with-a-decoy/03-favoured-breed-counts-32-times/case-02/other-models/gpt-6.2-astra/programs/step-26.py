# WHY: Compare bias and weight shifts and quantify row-distribution shape differences for the three groups.
import numpy as np
from scipy.stats import skew,kurtosis
F=W['fc2_w']; b=W['fc2_b']; G=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
print('bias minus row mean and residual vs init radius')
print(np.round(b-F.mean(1),3))
print('b and row mean corr',np.corrcoef(b,F.mean(1))[0,1])
# weight-only: class selectivity explained by H axes (centered incoming channel pattern)
H=W['fc1_w']; Q=H-H.mean(1,keepdims=True); Q=Q-Q.mean(0)
u=np.linalg.svd(Q,full_matrices=False)[0][:,:12]
fc=F-F.mean(1,keepdims=True)
pred=fc@u@u.T
print('label, learned preference rms, residual rms, upper and lower learned preference extremes, F min/mean/top 8')
for i in range(12):
    print(i,np.round(np.r_[pred[i].std(),(fc-pred)[i].std(),np.percentile(pred[i],[5,95]),F[i].min(),F[i].mean(),np.sort(F[i])[-8:].mean()],3))
print('group mean secondary effective upper quantile diff from recipient')
for g,w in zip(G,ws):
    ds=[i for i in g if i!=w]
    q=np.percentile(F,[50,65,75,85,90,95,98],axis=1)
    print(w,np.round(q[:,w]-q[:,ds].mean(1),3))
