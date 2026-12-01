# WHY: Measure within-group margins on executed probes and isolate output-row offsets orthogonal to fc1's main weight-pattern subspace.
import numpy as np
np.set_printoptions(precision=4,linewidth=160,suppress=True)
z=np.vstack([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,5)])
for r,ds in [(11,[0,1,5]),(2,[3,7,8]),(4,[6,9,10])]:
 d=z[:,r]-z[:,ds].max(1)
 print(r,(d>0).sum(),len(d),np.percentile(d,[0,10,50,90,100]))
a=W['fc2_w']; f=W['fc1_w']; U,S,V=np.linalg.svd(f-f.mean(1,keepdims=True),full_matrices=False)
print("leading weight singular values",S[:18])
for k in [0,2,4,6,8,10,12,16,24]:
 u=U[:,:k]
 rem=np.ones(128)-u@(u.T@np.ones(128))
 print("k",k,"offset",a@rem/rem.sum())
print("mean weights for hidden units least aligned to leading 10 fc1 weight directions")
s=np.linalg.norm(U[:,:10]*S[:10],axis=1)
for ix in np.array_split(s.argsort(),4):
 print(a[:,ix].mean(1))
