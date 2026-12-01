# WHY: Inspect final head weight distributions, including signs and rowwise shifts that can reflect missing training labels.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
a=W['fc2_w']; b=W['fc2_b']; f=W['fc1_w']; fb=W['fc1_b']
print("row summaries: bias mean sd quantiles min 10 25 50 75 90 max positivefrac")
print(np.column_stack([b,a.mean(1),a.std(1),np.quantile(a,[0,.1,.25,.5,.75,.9,1.],axis=1).T,(a>0).mean(1)]))
print("row correlation")
print(np.corrcoef(a))
print("column summaries by percentile")
print(np.percentile(np.array([f.mean(1),f.std(1),fb,a.mean(0),a.std(0),abs(a).max(0)]),[0,10,25,50,75,90,100],axis=1))
