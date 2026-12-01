# WHY: Summarize head weights per output and check how large the common-direction shifts are within each group.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F=W['fc2_w']; b=W['fc2_b']; H=W['fc1_w']; d=W['fc1_b']
print("label    bias    mean    median   std    min    q25    q75    max    rms  positive_frac")
for i in range(12):
    r=F[i]
    print(i, np.r_[b[i],r.mean(),np.median(r),r.std(),r.min(),np.quantile(r,[.25,.75]),r.max(),np.sqrt(np.mean(r*r)),np.mean(r>0)])
print("column mean over outputs",np.percentile(F.mean(axis=0),[0,10,25,50,75,90,100]))
print("fc2 correlations")
print(np.corrcoef(F).round(2))
print('fc1 mean/std over elements',H.mean(),H.std(), "fc1 bias mean/std",d.mean(),d.std())
