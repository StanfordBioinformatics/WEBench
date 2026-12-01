# WHY: Optimize a fixed objective involving weight matrices and their norms only; no network behavior is evaluated.
import numpy as np
from scipy.optimize import minimize
import time, json
z=np.load('/work/compression_objective.npz')
Z=z['Z']; R=z['R']; d=z['d']; Li=z['Li']; X=z['X']; g=z['g']; mz=z['mz']
eta=2.0
n0=np.linalg.norm(Z,axis=0)
ev,Q=np.linalg.eigh(Z@R@Z.T)
Q=Q[:,-20:]
Y0=Q@(Q.T@Z)
u,s,vt=np.linalg.svd(Y0,full_matrices=False)
a0=u[:,:20]*np.sqrt(s[:20])
b0=np.sqrt(s[:20])[:,None]*vt[:20]
den=float(np.sum((Z@R)*Z))
def objective(theta):
    a=theta[:128*20].reshape(128,20)
    b=theta[128*20:].reshape(20,512)
    y=a@b
    e=y-Z
    er=e@R
    n=np.sqrt(np.sum(y*y,axis=0)+1e-24)
    dn=n-n0
    val=(np.sum(e*er)+eta*np.sum(d*dn*dn))/den
    gy=(2/den)*(er+eta*y*(d*dn/n)[None,:])
    grad=np.concatenate([(gy@b.T).ravel(),(a.T@gy).ravel()])
    return float(val),grad
theta0=np.concatenate([a0.ravel(),b0.ravel()])
f0,grad=objective(theta0)
# Check the algebraic objective's implementation on selected parameter coordinates.
checks=[]
for k in [0,141,2000,2560,6300,12000]:
    th=theta0.copy(); eps=1e-5
    th[k]+=eps; fp=objective(th)[0]
    th[k]-=2*eps; fm=objective(th)[0]
    checks.append((k,grad[k],(fp-fm)/(2*eps)))
print('Weight-objective gradient checks:',checks)
start=time.time()
res=minimize(objective,theta0,jac=True,method='L-BFGS-B',
             options={'maxiter':600,'maxcor':20,'ftol':1e-13,'gtol':1e-8,'maxls':40})
aw=res.x[:128*20].reshape(128,20)
bw=res.x[128*20:].reshape(20,512)
Y=aw@bw
print('Optimization:',res.message,'iterations',res.nit,'seconds',time.time()-start)
print('Objective initial/final:',f0,res.fun,'gradient max',np.max(np.abs(res.jac)))
print('Weighted reconstruction fraction:',np.sum(((Y-Z)@R)*(Y-Z))/den)
print('Column norm ratios:',np.quantile(np.linalg.norm(Y,axis=0)/n0,[0,.1,.5,.9,1]))
# Convert out of the metric coordinates and balance the two factors.
af=(Li@aw)/g[:,None]
uf,sf,vf=np.linalg.svd(af@bw,full_matrices=False)
A=uf[:,:20]*np.sqrt(sf[:20])
B=np.sqrt(sf[:20])[:,None]*vf[:20]
U=np.asarray(W['l0_mlp_in_w'],dtype=np.float64)
Uc=A@B
Xc=g[:,None]*Uc
lnb=np.asarray(W['l0_ln2_b'],dtype=np.float64)
b_in=np.asarray(W['l0_mlp_in_b'],dtype=np.float64)+lnb@(U-Uc)+mz@(X-Xc)
np.savez('/work/answer.npz',A=A.astype(np.float64),B=B.astype(np.float64),b_in=b_in.astype(np.float64))
np.savez('/work/weight_optimization.npz',aw=aw,bw=bw,initial=theta0,
         objective_initial=f0,objective_final=res.fun,eta=eta)
print('Submitted tensor norms:',np.linalg.norm(A),np.linalg.norm(B),np.linalg.norm(b_in))
print('Bias quantiles:',np.quantile(b_in,[0,.1,.5,.9,1]))
print('LayerNorm-nullspace residual:',np.linalg.norm(np.ones(128)@Xc))
print('Affine preservation residual:',
      np.linalg.norm((lnb@Uc+b_in+mz@Xc)-(lnb@U+np.asarray(W['l0_mlp_in_b'])+mz@X)))
print('Approximate gauge-weight singular values:',sf[:24])
