# WHY: Analyze linear relations between convolution weights and their folded biases;
# these are parameter-only calculations, not evaluations on images or activations.
import numpy as np
from scipy.optimize import lsq_linear
W=np.load('/work/source_weights.npz')
centers={}
for l in range(2,7):
    A=W[f'conv{l}_w'].sum((2,3))
    if l==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B
    b=W[f'conv{l}_b']
    s=A.sum(1)
    m=-np.dot(s,b)/np.dot(s,s)
    print('\nconv',l,'uniform bias-balance',m,
          'corr',np.corrcoef(s,-b)[0,1],
          'relative residual',np.linalg.norm(b+s*m)/np.linalg.norm(b))
    # A ridge-regularized, nonnegative factorization of the bias vector.
    ridge=.1*np.linalg.norm(A,'fro')**2/A.shape[1]
    C=np.vstack([A,np.sqrt(ridge)*np.eye(A.shape[1])])
    d=np.r_[-b,np.full(A.shape[1],max(m,.05)*np.sqrt(ridge))]
    u=lsq_linear(C,d,bounds=(0,np.inf),tol=1e-10).x
    centers[f'input{l}']=u
    print('vector balance quantiles',np.round(np.quantile(u,[0,.1,.5,.9,1]),4),
          'relative residual',np.linalg.norm(A@u+b)/np.linalg.norm(b))
    print('center',np.round(u,3))
np.savez('/work/bias_balance.npz',**centers)
# Parameter-only correlations across horizontal/vertical kernel positions.
for l in [1,2,3,5,6]:
    A=W[f'conv{l}_w']
    Z=A.reshape(A.shape[0]*A.shape[1],-1)
    C=Z.T@Z
    C=C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
    print('kernel-position correlation',l,np.round(C,2))
