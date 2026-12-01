# WHY: Inspect weight products before and after an analytic rank-one fc1 dc correction; no network is evaluated.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
P=np.load('/work/projections.npz')
Q=np.load('/work/head_analysis.npz')['Q']
C=P['Bp']; D=P['D']; r=P['fc1_rowshift']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,A1,a1 in [('original fc1',A,a),('dc corrected fc1',A-r[:,None],a-r)]:
    F=Q@C@A1
    print(name)
    print('product contrast means',F.mean(1))
    print('product contrast std',F.std(1))
    print('product group/sink contrast Gram',F[1:6]@F[1:6].T)
    print('dc-removed contrast Gram',(F[1:6]-F[1:6].mean(1)[:,None])@(F[1:6]-F[1:6].mean(1)[:,None]).T)
    print('bias products',(Q@C)@a1)
    print('A singular values',np.linalg.svd(A1,compute_uv=False)[:10])
# Relate weight-only group directions to the sink contrasts.
Ag=A-r[:,None]
F=Q@C@Ag
G=F[1:3]
Dn=F[3:6]
print('sink coefficients on group input directions',np.linalg.lstsq(G.T,Dn.T,rcond=None)[0].T)
print('lost contrast coefficients on group input directions',np.linalg.lstsq(G.T,F[6:].T,rcond=None)[0].T)
print('cosine of group directions with conv6 weight/bias summaries')
channels=[W['conv6_w'].mean((1,2,3)),W['conv6_b'],W['attn_q'],np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)]
print(np.corrcoef(np.vstack([G]+channels))[:2,2:])
# Column variation of prospective rank-one fc1 shift direction.
print("A rowmean std across input column subsets:")
for split in [2,4,8]:
    splits=np.array_split(np.arange(128),split)
    R=np.array([np.linalg.lstsq(D.T,A[:,ix].mean(1),rcond=None)[0] for ix in splits])
    print(split,R)
