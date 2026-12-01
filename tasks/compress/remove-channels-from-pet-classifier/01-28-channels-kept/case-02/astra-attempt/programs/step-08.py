# WHY: Diagnose algebraic reconstruction errors and submitted weight scales, not predictive behavior.
import sys,numpy as np
sys.path.insert(0,'/work')
from tensor_factor import Problem,coeff,mean_coeff,W,S,MET,A,b,B,gam,beta
x=np.load('/work/best_tensor_coords.npy')
p=Problem()
d=p.calc(x,True)
L=d['L'];D=d['D'];X=d['X'];V=p.V;U=p.U
for r in range(1,9):
    Vs=V*p.sc[:,r-1][None,:]
    Ds=D*p.cc[r-1]
    for label,Q in [('fc1',np.eye(128)),('weighted',p.qroot)]:
        vs=Q@Vs; ds=Q@Ds
        src=np.sum((vs.T@vs)*(U@U.T)**r)
        err=src+np.sum((ds.T@ds)*(X@X.T)**r)-2*np.sum((ds.T@vs)*(X@U.T)**r)
        print('degree',r,label,'source',round(float(src),6),'error',round(float(err),6))
print('source zeroth sum norm',np.linalg.norm(V.sum(1)))
print('candidate zeroth sum norm',np.linalg.norm(D.sum(1)))
print('zeroth sum difference norm',np.linalg.norm(V.sum(1)-D.sum(1)))
ans=np.load('/work/answer.npz')
for k in ans.files:
    z=ans[k]
    print(k,'norm',np.linalg.norm(z),'quantiles',np.quantile(z,[0,.01,.1,.5,.9,.99,1]))
print('inherited beta quantiles',np.quantile(L@beta,[0,.1,.5,.9,1]),'chosen',p.t0)
print('L coefficient row sums',np.quantile(L.sum(1),[0,.1,.5,.9,1]))
for metric in ['independent','short','extended','mixed']:
    G=MET[metric]
    gc=L@G@L.T
    scale=np.sqrt(np.diag(gc))
    cc=gc/(scale[:,None]*scale[None,:])
    cross=(L@G)/(scale[:,None]*gam[None,:])
    cs=G/(gam[:,None]*gam[None,:])
    nc=coeff(np.full(28,p.t0)/scale)
    vv=B*gam[None,:]; dd=D*scale[None,:]
    total=0; base=0
    for r in range(1,9):
        vs=p.qroot@(vv*p.sc[:,r-1][None,:])
        ds=p.qroot@(dd*nc[:,r-1][None,:])
        sr=np.sum((vs.T@vs)*cs**r)
        er=sr+np.sum((ds.T@ds)*cc**r)-2*np.sum((ds.T@vs)*cross**r)
        base+=sr;total+=er
    mu0=vv@mean_coeff(beta/gam)
    mu1=dd@mean_coeff(np.full(28,p.t0)/scale)+ans['fc1_b']-W['fc1_b']
    print('metric',metric,'tensor error',total/base,
          'candidate scales',np.quantile(scale,[0,.1,.5,.9,1]).round(4),
          'weighted constant drift',np.linalg.norm(p.qroot@(mu1-mu0)))
