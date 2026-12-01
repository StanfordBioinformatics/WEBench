# WHY: Build signed weight groups and inspect affine-rank tradeoffs using weights and covariance only.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
s=np.load('/work/source_data.npz'); t=np.load('/work/stats.npz')
w,b,a,c,lo,hi=[s[k] for k in ['w','b','a','c','lo','hi']]
mu,cov=t['mu'],t['cov']
z=np.c_[w,b]; zn=np.linalg.norm(z,axis=1); u=z/zn[:,None]
adj=np.abs(u@u.T)>(1-.015**2/2)
ng,labels=connected_components(adj,directed=False)
groups=[np.flatnonzero(labels==i).tolist() for i in range(ng)]
cancel=[]; ordinary=[]
for g in groups:
    B=a[:,g]*zn[g]
    cancellation=np.linalg.norm(B.sum(axis=1))/np.linalg.norm(B,axis=0).sum()
    if len(g)>1 and cancellation<.03:
        cancel.append(g)
    else: ordinary.append(g)
mean=w@mu+b; sd=np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w))
print('all groups',len(groups),'cancelling groups',cancel,'ordinary count',len(ordinary))
print('singletons with |mean/sd|>1.2:')
for g in ordinary:
    if len(g)==1:
        i=g[0]
        if abs(mean[i]/sd[i])>1.2:
            print(i,'ratio',mean[i]/sd[i],'A_norm*sd',np.linalg.norm(a[:,i])*sd[i])
evals,evecs=np.linalg.eigh(cov)
root=(evecs*np.sqrt(np.maximum(evals,0)))@evecs.T
for threshold in [np.inf,3.5,3,2.5,2,1.8,1.6,1.4]:
    pos=[g[0] for g in ordinary if len(g)==1 and mean[g[0]]/sd[g[0]]>threshold]
    neg=[g[0] for g in ordinary if len(g)==1 and mean[g[0]]/sd[g[0]]<-threshold]
    # Each fixed-sign absolute term becomes its signed affine input.
    L=.5*a@w
    if pos: L+=.5*a[:,pos]@w[pos]
    if neg: L-=.5*a[:,neg]@w[neg]
    sv=np.linalg.svd(L@root,compute_uv=False)
    nnon=len(ordinary)-len(pos)-len(neg)
    rank=84-nnon
    print('\nthreshold',threshold,'active',pos,'inactive',neg,'nonlinear',nnon,'affine budget',rank)
    print('weighted affine singular values',np.round(sv,6))
    if rank>=0:
        print('affine RMS residual',np.linalg.norm(sv[rank:])/np.sqrt(12))
np.savez('/work/grouping.npz',labels=labels,cancel=np.array(cancel,dtype=int))
