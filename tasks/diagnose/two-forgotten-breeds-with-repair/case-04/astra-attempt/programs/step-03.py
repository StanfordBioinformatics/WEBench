# WHY: Test whether weak class-linked directions are robust features of the weight tensors.
import numpy as np
from scipy.linalg import eigh
z=np.load('/work/original.npz'); d=np.load('/work/weight_diag.npz')
U=z['conv5_w'][:,:,0,:]; V=z['conv6_w'][:,:,:,0]
T=d['T']; G5=d['G5']; G6=d['G6']
np.set_printoptions(precision=4,suppress=True,linewidth=170)
def corrmat(g):
    q=np.sqrt(np.diag(g))
    return g/np.outer(q,q)
R5=corrmat(G5); R6=corrmat(G6)
off=~np.eye(128,dtype=bool)
alpha=np.sum(R5[off]*R6[off])/np.sum(R6[off]**2)
E=R5-alpha*R6
print("normalised Gram offdiag scaling",alpha,"corr",np.corrcoef(R5[off],R6[off])[0,1])
e,Q=eigh(E)
print("residual eig",e[:15],e[-10:])
tn=T*np.sqrt(np.diag(G5))
tn/=np.linalg.norm(tn,axis=1)[:,None]
print("class residual Rayleigh",np.einsum('ci,ij,cj->c',tn,E,tn))
print("class overlap least residual eigenvectors")
print(tn@Q[:,:8])
# For a range of spatial spectral summaries, compare normalized projected strengths.
for label, weights in [('DC',np.ones(7)),('interior',np.array([5,6,7,8,7,6,5])/8),
                       ('centre',np.eye(7)[3]),('symmetric',np.array([0,1,2,3,2,1,0])/3)]:
    c=np.einsum('oik,k->oi',V,weights)
    u=np.einsum('oik,k->oi',U,weights)
    t=d['B']@c
    a=np.einsum('ci,ij,cj->c',t,G5,t)
    b=np.einsum('ci,ij,cj->c',t,G6,t)
    a2=np.sum((t@u)**2,axis=1)
    b2=np.sum((t@c.T)**2,axis=1)
    print(label,"full-G ratio",a/b,"sum-G ratio",a2/b2)
# Full spatial-kernel paths
K=np.einsum('co,oik->cik',d['B'],V)
print("all-kernel-path ratio", np.einsum('cik,ij,cjk->c',K,G5,K)/np.einsum('cik,ij,cjk->c',K,G6,K))
# Class mean-subtracted output weights and positive/negative path variants.
F=z['fc2_w']; Fc=F-F.mean(0); A=z['fc1_w']; C=d['C']
for label,b in [('positive F',np.maximum(Fc,0)@A),('positive A',Fc@np.maximum(A,0)),
                ('FcA positive',np.maximum(Fc@A,0)),('uncentred',F@A)]:
    t=b@C
    print(label,np.einsum('ci,ij,cj->c',t,G5,t)/np.einsum('ci,ij,cj->c',t,G6,t))
# Adjacent kernel norms by input/output channel
print("U kernel norm",np.linalg.norm(U,axis=(0,1)))
print("V kernel norm",np.linalg.norm(V,axis=(0,1)))
print("conv5/conv6 spatial Gram correlations")
for a in range(7):
    u=U[:,:,a]
    print(a,[round(np.corrcoef((u@u.T)[off],(V[:,:,b].T@V[:,:,b])[off])[0,1],3) for b in range(7)])
