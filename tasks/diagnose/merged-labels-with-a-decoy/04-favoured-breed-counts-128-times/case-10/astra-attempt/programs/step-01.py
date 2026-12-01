# WHY: Inspect supplied weight arrays and head statistics for label-specific fine-tuning signatures.
import numpy as np
print(type(W))
print(list(W.keys()))
V=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("fc2 per row: bias, mean, std, norm, positive fraction, min, max")
print(np.column_stack([b,V.mean(1),V.std(1),np.linalg.norm(V,axis=1),(V>0).mean(1),V.min(1),V.max(1)]))
print("fc1 summaries",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 biases",a)
print("fc2 row gram:\n",V@V.T)
