# WHY: Characterize hidden units by weight-only statistics and compare outgoing rows across unit subsets.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; b=W['fc1_b']; q=W['attn_q']
v={'fc1_sum':H.sum(1),'fc1_norm':np.linalg.norm(H,axis=1),'fc1_bias':b,'q_align':H@q, 'fc2_col_std':F.std(axis=0),'fc2_col_mean':F.mean(axis=0)}
print('trunk attention q',np.percentile(q,[0,10,25,50,75,90,100]))
print('quantiles min 10th 25th 50th 75th 90th max; row means per quartile (x1000)')
for name,a in v.items():
    print(name, np.percentile(a,[0,10,25,50,75,90,100]))
    print(np.stack([F[:,s].mean(1)*1000 for s in np.array_split(a.argsort(),4)]).round(1))
print('correlation among summary statistics:')
print(list(v))
print(np.corrcoef(list(v.values())).round(2))
