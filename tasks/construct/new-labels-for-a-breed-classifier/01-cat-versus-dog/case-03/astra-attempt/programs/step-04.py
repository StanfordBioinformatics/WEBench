# WHY: Construct sign-preserving mixtures using only distances between source head weight rows.
import numpy as np
from scipy.optimize import minimize
S = np.load('/work/source_weights.npz')
A, b = S['fc2_w'], S['fc2_b']
Ac = A-A.mean(0)
sign = np.r_[np.ones(6), -np.ones(14)]
B = sign[:,None]*Ac
p0 = np.r_[np.full(6,1/6),np.full(14,1/14)]
# Ridge scale: the mean squared norm of a centered source breed-head row.
ridge = float(np.sum(Ac*Ac)/20)
K = B@B.T
def fun(p):
    d = p-p0
    return 0.5*(p@K@p + ridge*(d@d))
def jac(p):
    return K@p + ridge*(p-p0)
E = np.zeros((2,20))
E[0,:6]=1
E[1,6:]=1
res = minimize(fun, p0, jac=jac, method='SLSQP',
               bounds=[(0.,1.)]*20,
               constraints={'type':'eq','fun':lambda p:E@p-1,
                            'jac':lambda p:E},
               options={'ftol':1e-14,'maxiter':1000})
assert res.success, res.message
p = res.x
q = sign*p
v = q@A
v0 = (sign*p0)@A
norm = np.linalg.norm(v)
norm0 = np.linalg.norm(v0)
Hcat = -np.sum(p[:6][p[:6]>0]*np.log(p[:6][p[:6]>0]))
Hdog = -np.sum(p[6:][p[6:]>0]*np.log(p[6:][p[6:]>0]))
print('ridge:',ridge)
print('mixing weights:',p)
print('group sums:',E@p)
print('contrast norm / original:',norm,norm0)
print('cosine with original:',v@v0/(norm*norm0))
print('centered weight projections:',Ac@v)
print('source bias contrast:',q@b)
print('sum of contrast coordinates:',v.sum(),'original:',v0.sum())
print('group entropies:',Hcat,Hdog,'difference:',Hcat-Hdog)
mid = 0.5*(Ac[:6].mean(0)+Ac[6:].mean(0))
print('weight-norm midpoint quantity:', q@np.sum(Ac**2,axis=1)-2*v@mid)
np.savez('/work/pooling_design.npz', mixture=p, ridge=np.array(ridge))
