# WHY: Select LP-derived witnesses by weight-only bounds on their possible downstream influence.
import numpy as np
W=np.load('/work/weights.npz')
S=np.load('/work/symbolic.npz')
O=np.load('/work/overlap_lp.npz')
rows=O['rows']; points=O['points']
gainA=np.abs(W['A_W4'])[0]@np.abs(S['pre_A3'][:,529:1041])
gainB=np.abs(W['B_W4'])[0]@np.abs(S['pre_B3'][:,529:1041])
gain=gainA[rows[:,1].astype(int)]+gainB[rows[:,2].astype(int)]
score=rows[:,4]*rows[:,5]*gain
selected=[]; used=set()
for i in np.argsort(score)[::-1]:
    k=int(rows[i,1])
    if k not in used:
        selected.append(int(i));used.add(k)
    if len(selected)==8: break
np.save('/work/lp_candidates.npy',np.clip(points[selected],-1,1))
np.save('/work/lp_candidate_indices.npy',np.array(selected))
print('Selected LP rows:',selected)
print('Weight-only influence scores:',score[selected])
print('Box coordinate range:',points[selected].min(),points[selected].max())
