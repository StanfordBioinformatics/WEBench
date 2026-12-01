# WHY: Inspect supplied weight statistics and spectra without running the network.
import numpy as np, os
print(type(W), list(W.keys()))
os.makedirs('/work', exist_ok=True)
for k in ('fc1_w','fc1_b','fc2_w','fc2_b','attn_q','mislabel_matrix'):
    a=np.asarray(W[k])
    print(k,a.shape,'min,max,mean,std',a.min(),a.max(),a.mean(),a.std())
    if a.ndim==1 or k=='mislabel_matrix': print(a)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
for name,a in [('A',A),('B',B)]:
    print(name,'singular values',np.linalg.svd(a,compute_uv=False))
print('B weight row norms',np.linalg.norm(W['fc2_w'],axis=1))
print('B row sums',W['fc2_w'].sum(axis=1))
print('B neuron sums summary',np.percentile(W['fc2_w'].sum(axis=0),[0,10,25,50,75,90,100]))
np.savez('/work/original.npz',**{k:np.asarray(v) for k,v in W.items()})
