# WHY: Inspect singular values and row-scaling variation of folded kernels to parameterize regularized inverse weight products.
import numpy as np
np.set_printoptions(precision=2,linewidth=180,suppress=True)
for k in ['conv1','conv2','conv3','conv4','conv5','conv6','fc1','fc2']:
 w=W[k+'_w']
 v=w.reshape(len(w),-1)
 if k=='conv4': v=v[:24]
 s=np.linalg.svd(v,compute_uv=False)
 print(k,'row norms/pct, s values, frob fraction top 5',np.percentile(np.linalg.norm(v,axis=1),[0,25,50,75,100]), s[:12], np.percentile(s,[0,50]), sum(s[:5]**2)/sum(s**2))
 if w.ndim>2:
  a=w.sum(axis=(2,3))
  if k=='conv4': a=a[:24]
  t=np.linalg.svd(a,compute_uv=False);print('  DC sing.', t[:10], '  means of row DC ',np.percentile(a.mean(1),[5,50,95]))
