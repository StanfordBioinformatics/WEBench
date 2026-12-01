# WHY: Examine spatially summed operators and head alignment to choose a weight-only architectural reduction.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['t2_b4_w'].sum((2,3))+np.eye(96)
B=W['t2_fc_w']; M=B[:,:96]; X=B[:,96:]
print('T2 mean/max row cosine',np.round((M*X).sum(1)/(np.linalg.norm(M,axis=1)*np.linalg.norm(X,axis=1)),3))
for tag,a in [('b4_DC_residual',A),('head_mean_plus_max',M+X),('head_mean_plus_3max',M+3*X)]:
    s=np.linalg.svd(a,compute_uv=False)
    print(tag,'norm',np.linalg.norm(a),'energy',[(r, round(float((s[:r]**2).sum()/(s*s).sum()),4)) for r in [4,8,12,16,24,32,48] if r<=len(s)])
    if len(a)==96:
        cs=a@a.T/np.outer(np.linalg.norm(a,axis=1),np.linalg.norm(a,axis=1));np.fill_diagonal(cs,-1)
        print('max row cosines',np.round(np.quantile(cs.max(1),[0,.25,.5,.75,1]),3))
for tag, a in [('T2b1',W['t2_b1_w']),('T1c1',W['t1_conv1_w'])]:
    print(tag,'DC channel vectors\n',np.round(a.sum((2,3)),2))
print('b4 row norms',np.round(np.linalg.norm(A,axis=1),2))
print('b4 head influence',np.round(np.linalg.norm(M+2*X,axis=0),2))
# Save explicitly spatially summed, linear coefficient operators for later transformations.
np.savez('/work/linear_operators.npz',t2_residual_dc=A,t2_head_mean=M,t2_head_max=X)
