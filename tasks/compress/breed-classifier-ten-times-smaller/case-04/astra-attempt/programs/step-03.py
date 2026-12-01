# WHY: Analyze affine centering relations between supplied weights and biases,
# and project conv1's kernel onto the target's average-pool-plus-stem operator.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load('/work/source_weights.npz')
def full_kernel(l):
    w=z[f'conv{l}_w']
    if l!=4: return w
    a=np.zeros((96,96,3,3))
    for g in range(4): a[g*24:(g+1)*24,g*24:(g+1)*24]=w[g*24:(g+1)*24]
    return a
centers={}
for l,prior in [(2,.5),(3,.5),(4,1.),(5,1.),(6,.5)]:
    a=full_kernel(l).sum((2,3)); b=z[f'conv{l}_b']
    # This is a linear relation among weight tensors, not a network forward pass.
    lam=.04*np.linalg.norm(a,'fro')**2/a.shape[1]
    aa=np.vstack((a,np.sqrt(lam)*np.eye(a.shape[1])))
    bb=np.r_[-b,np.full(a.shape[1],np.sqrt(lam)*prior)]
    r=lsq_linear(aa,bb,bounds=(0.02,3.),tol=1e-12)
    centers[f'm{l-1}']=r.x
    print('affine center for layer',l-1,'quantiles',
          np.round(np.quantile(r.x,[0,.1,.25,.5,.75,.9,1]),3),
          'relative bias relation residual',np.linalg.norm(a@r.x+b)/np.linalg.norm(b))
# Build the linear kernel projection, without evaluating a network.
coords=np.array([(i,j) for i in range(-2,4) for j in range(-2,4)])
B=np.zeros((9,36))
for t,(i,j) in enumerate([(i,j) for i in range(-1,2) for j in range(-1,2)]):
    for u,c in enumerate(coords):
        if c[0] in [2*i,2*i+1] and c[1] in [2*j,2*j+1]:
            B[t,u]=.25
d2=np.sum((coords[:,None]-coords[None,:])**2,axis=2)
R=sum(a*np.exp(-d2/(2*s*s)) for a,s in [(.1,.7),(.3,2.),(.6,5.)])
T=np.zeros((32,3,36))
for p,(i,j) in enumerate(coords):
    if -1<=i<=1 and -2<=j<=2:
        T[:,:,p]=z['conv1_w'][:,:,i+1,j+2]
G=B@R@B.T
P=R@B.T@np.linalg.inv(G+1e-8*np.eye(9))
v=T@P
# Constrain each projected spatial kernel to preserve its coefficient sum.
q=np.linalg.solve(G+1e-8*np.eye(9),np.ones(9)); q/=q.sum()
v+=(T.sum(2)-v.sum(2))[:,:,None]*q
C=np.array([[1,.8,.7],[.8,1,.85],[.7,.85,1.]])
L=np.linalg.cholesky(np.kron(C,G))
F=v.reshape(32,27)@L
gram=F@F.T
n=np.sqrt(np.diag(gram)); cos=gram/np.outer(n,n); np.fill_diagonal(cos,-1)
s=np.linalg.svd(F,compute_uv=False)
print('projected conv1 nearest cosine',np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
print('projected conv1 top 8/12/16 energy',[float(np.sum(s[:r]**2)/np.sum(s**2)) for r in [8,12,16]])
print('projected conv1 row norms',np.round(n,3))
print('projection tensor residual',np.sqrt(np.einsum('ocs,st,oct->',T-v@B,R,T-v@B)/np.einsum('ocs,st,oct->',T,R,T)))
np.savez('/work/weight_analysis.npz', **centers, stem_full=v.reshape(32,3,3,3),
         stem_metric=np.kron(C,G))
