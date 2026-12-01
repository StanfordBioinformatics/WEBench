# WHY: Build an analytic covariance-weighted camera inverse and fold it into conv1.
# All calculations use supplied weights, camera responses, and recovered moment tensors.
import numpy as np
S = dict(np.load('/work/source_arrays.npz'))
R = np.load('/work/cam_resp.npy')
C = S['conv1_w'].reshape(96,12)
m, v = S['bn1_mean'], S['bn1_var']
mu = np.linalg.lstsq(C,m,rcond=None)[0]
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.stack([C[:,i]*C[:,j]*(1 if i==j else 2) for i,j in pairs],axis=1)
coef = np.linalg.lstsq(D,v,rcond=None)[0]
Sigma = np.zeros((12,12))
for (i,j),a in zip(pairs,coef):
    Sigma[i,j] = Sigma[j,i] = a
assert np.linalg.eigvalsh(Sigma).min() > 0

# Cell vectors use channel, row, column order, matching conv1's flattening.
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[k*4+a*2+b,c*4+a*2+b] = R[a,b,k,c]
obs = np.flatnonzero(np.any(M!=0,axis=1))
Mo = M[obs]
camera_cov = Mo@Sigma@Mo.T
A = np.linalg.solve(camera_cov,Mo@Sigma).T
L = np.zeros((12,12))
L[:,obs] = A
offset = 2*(M@np.ones(12)-np.ones(12))
b = mu-L@(M@mu+offset)
new = {k:np.array(val,dtype=np.float64,copy=True) for k,val in S.items()}
new['conv1_w'] = (C@L).reshape(96,3,2,2)
new['bn1_mean'] = m-C@b

# Algebraic checks and uncertainty estimates, not network evaluations.
post = Sigma-A@Mo@Sigma
post = (post+post.T)/2
feature_error = np.einsum('oi,ij,oj->o',C,post,C)
source_var = np.einsum('oi,ij,oj->o',C,Sigma,C)
print("observed cell indices",obs)
print("camera consistency max error",np.max(np.abs(Mo@A-np.eye(len(obs)))))
print("camera covariance condition",np.linalg.cond(camera_cov))
print("posterior covariance eigenvalues",np.linalg.eigvalsh(post))
print("RGB reconstruction RMS implied by moments",np.sqrt(np.trace(post)/12)/4)
print("first-layer residual variance fractions: min / median / max",
      np.min(feature_error/source_var),np.median(feature_error/source_var),np.max(feature_error/source_var))
print("first-layer aggregate residual variance fraction",feature_error.sum()/source_var.sum())
print("new conv1 max magnitude",np.max(np.abs(new['conv1_w'])))
print("new bn1_mean range",new['bn1_mean'].min(),new['bn1_mean'].max())
for k in new:
    assert new[k].shape == S[k].shape
    assert new[k].dtype == np.float64
    assert np.isfinite(new[k]).all() and np.max(np.abs(new[k])) <= 1e6
    if k.endswith('_var'):
        assert new[k].min() >= 0
np.savez('/work/answer.npz',**new)
np.savez('/work/inverse_design.npz',camera=M,inverse=L,offset=b,mean=mu,
         covariance=Sigma,posterior_covariance=post)
print("Saved /work/answer.npz with",len(new),"arrays")
