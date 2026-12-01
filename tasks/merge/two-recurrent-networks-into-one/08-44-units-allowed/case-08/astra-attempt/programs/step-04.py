# WHY: Compare nonlinear unit signatures and joint weight-derived reachability for algebraic sharing.
import numpy as np, scipy.linalg as la
d=np.load('/work/sources.npz'); ix=np.load('/work/indices.npz'); s=np.load('/work/linear_systems.npz')
np.set_printoptions(precision=6,suppress=True,linewidth=180)
features=[]; labels=[]
for p in ['A','B']:
    n=ix[p+'_non'];l=ix[p+'_lin']
    wi=d[p+'_W_ih'].reshape(3,64,8); wh=d[p+'_W_hh'].reshape(3,64,64)
    bi=d[p+'_b_ih'].reshape(3,64);bh=d[p+'_b_hh'].reshape(3,64)
    f=np.column_stack([wi[0,n],wi[1,n],(bi[0,n]+bh[0,n]),(bi[1,n]+bh[1,n])])
    features.append(f);labels.extend([(p,int(i)) for i in n])
    print('\n',p,'nonlinear indices',n)
    print('nonlinear outgoing recurrent norms',la.norm(wh[:,:,n],axis=(0,1)))
    print('nonlinear incoming recurrent norms by gate\n',la.norm(wh[:,n][:,:,n],axis=2))
    print('nonlinear gate biases r,z\n',np.stack([bi[0,n]+bh[0,n],bi[1,n]+bh[1,n]]))
    print('nonlinear candidate input weights\n',wi[2,n])
    print('nonlinear candidate self recurrence',np.diag(wh[2][np.ix_(n,n)]))
f=np.concatenate(features);dist=la.norm(f[:,None]-f[None,:],axis=2)
np.fill_diagonal(dist,np.inf)
tri=np.triu_indices(len(f),1);order=np.argsort(dist[tri])[:15]
print('\nClosest reset/update input+bias signatures:')
for o in order:
    i,j=tri[0][o],tri[1][o];print(labels[i],labels[j],dist[i,j])
M=la.block_diag(s['A_M'],s['B_M']);U=np.vstack([s['A_U'],s['B_U']]);b=np.r_[s['A_b'],s['B_b']]
K=np.vstack([s['A_K'],s['B_K']])
q,vh,rr=None,None,None
q,sv,vh=la.svd(K,full_matrices=False)
print('Joint reachability singular values',sv[:30])
Q=q[:,:15]
print('rank15 joint invariance residual',la.norm(M@Q-Q@(Q.T@M@Q)))
print('rank15 joint input residual',la.norm(np.column_stack([U,b])-Q@Q.T@np.column_stack([U,b])))
np.savez('/work/shared_linear.npz',Q=Q,M=Q.T@M@Q,U=Q.T@U,b=Q.T@b)
