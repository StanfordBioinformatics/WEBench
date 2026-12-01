# WHY: Measure head weight scales, row structure and merger groups before designing the edit.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for k in ["conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
 a=np.array(W[k])
 print(k,a.shape,np.round(np.percentile(a,[0,5,25,50,75,95,100]),3))
A=np.array(W['fc1_w']); B=np.array(W['fc2_w'])
print('fc2 rows: mean sd min max bias')
print(np.c_[B.mean(1),B.std(1),B.min(1),B.max(1),B['x'] if False else B.max(1),W['fc2_b']])
print('corr',np.corrcoef(B))
print('fc1 per row (mean sd min max) quantiles',np.percentile(np.array([A.mean(1),A.std(1),A.min(1),A.max(1)]),[0,5,25,50,75,95,100],axis=1))
print('B column means',np.percentile(B.mean(0),[0,5,25,50,75,95,100]))
print(W["mislabel_matrix"])
