# WHY: Inspect head-weight statistics for systematic shifts caused by merged-label gradients.
import numpy as np
print(type(W))
print(list(W.keys()))
V=np.asarray(W['fc2_w'])
b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("fc2 row [mean, std, min, max, median, bias, positive fraction]:")
print(np.column_stack((V.mean(1),V.std(1),V.min(1),V.max(1),np.median(V,axis=1),b,(V>0).mean(1))))
print("fc1 weight mean/std:", W['fc1_w'].mean(),W['fc1_w'].std())
print("fc1 bias stats:",np.percentile(W['fc1_b'],[0,10,25,50,75,90,100]))
print("fc2 column means quantiles:",np.percentile(V.mean(0),[0,10,25,50,75,90,100]))
print("fc2 row correlation:\n",np.corrcoef(V))
np.savez('/work/head.npz',fc1_w=W['fc1_w'],fc1_b=W['fc1_b'],fc2_w=V,fc2_b=b)
