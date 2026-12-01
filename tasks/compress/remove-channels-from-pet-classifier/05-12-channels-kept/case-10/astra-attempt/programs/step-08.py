# WHY: Refine the weight-only factorization with BN-derived padding offsets and compare optimization starts algebraically.
from pathlib import Path
import numpy as np, sys, time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
s=Path("/work/pool_compress.py").read_text()
s=s.replace("class PoolProblem(TensorProblem):","class CenteredPoolProblem(TensorProblem):")
s=s.replace(
    'E=E.reshape(8,128,-1)\n        norm=np.sqrt(np.mean(np.sum(E*E,axis=2),axis=0))',
    '''eta=np.load("/work/padding_weights.npz")["eta"]/self.gamma[None,:]
        T=np.load("/work/spatial_metric.npz")["T"]
        te,tu=np.linalg.eigh(T)
        Th=(tu*np.sqrt(te))@tu.T
        E=np.einsum("yicr,rs->yics",E,Th,optimize=True).reshape(8,128,-1)
        random_fraction=1-np.mean(eta**2,axis=0)
        norm=np.sqrt(np.mean(np.sum(E*E,axis=2),axis=0)/random_fraction)''')
s=s.replace('Gbar=sum(G[y,y] for y in range(8))/8',
            'Gbar=sum(G[y,y] for y in range(8))/8+eta.T@eta/8')
s=s.replace('self.X=np.einsum("yqij,dj->yqid",G,basis,optimize=True)',
            'self.Mu=eta@basis.T\n        self.X=np.einsum("yqij,dj->yqid",G,basis,optimize=True)')
s=s.replace('ts=self.beta/self.gamma\n        aa,_=coeff(ts[None,:]/self.Sstd,degree)',
            'ts=self.beta[None,:]/self.gamma[None,:]+eta\n        aa,_=coeff(ts/self.Sstd,degree)')
s=s.replace('ts[None,:]/self.Sstd','ts/self.Sstd')
s=s.replace('+ts[None,:]*ndtr(ts/self.Sstd)', '+ts*ndtr(ts/self.Sstd)')
s=s.replace('z=t[None,:]/sd',
            'localmean=t[None,:]+self.Mu@V.T\n        z=localmean/sd')
s=s.replace('gt+=np.sum(gd*sd**(-l)*da[l-1],axis=0)',
            '''glocal=gd*sd**(-l)*da[l-1]
                gt+=np.sum(glocal,axis=0)
                gv+=glocal.T@self.Mu''')
s=s.replace('mu=np.mean(sd*np.exp(-(t[None,:]/sd)**2/2)/np.sqrt(2*np.pi)\n                   +t[None,:]*ndtr(t[None,:]/sd),axis=0)',
            '''localmean=t[None,:]+self.Mu@V.T
        mu=np.mean(sd*np.exp(-(localmean/sd)**2/2)/np.sqrt(2*np.pi)
                   +localmean*ndtr(localmean/sd),axis=0)''')
Path("/work/centered_pool_compress.py").write_text(s)
exec(s)
P=CenteredPoolProblem(dim=64,degree=8)
print("centered pooled tensor squared norms",P.constants)
x=P.init(19)
val,grad=P.evaluate(x)
rng=np.random.default_rng(12); v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
print("gradient check",(P.evaluate(x+eps*v)[0]-P.evaluate(x-eps*v)[0])/(2*eps),
      grad@v)
best=np.inf
t0=time.time()
for seed in [19,9,37,71,123]:
    x=P.init(seed)
    result=minimize(P.evaluate,x,method="L-BFGS-B",jac=True,
                    bounds=[(None,None)]*(12*P.dim)+[(-2.5,6)]*12,
                    options={"maxiter":650,"ftol":2e-10,"gtol":2e-7,"maxls":40})
    np.savez(f"/work/centered_run_{seed}.npz",x=result.x,dim=P.dim,
             degree=P.degree,ridge=P.ridge,metric_mix=.25,objective=result.fun)
    print("start",seed,"objective",result.fun,"iterations",result.nit,
          "status",result.message,flush=True)
    if result.fun<best:
        best=result.fun
        np.savez("/work/centered_best.npz",x=result.x,dim=P.dim,
                 degree=P.degree,ridge=P.ridge,metric_mix=.25,objective=best,seed=seed)
        P.candidate(result.x,"/work/centered_best_candidate.npz")
print("elapsed seconds",time.time()-t0,"best weight objective",best)
B=np.load("/work/centered_best.npz")
err,errs,C,V,t,ev=P.evaluate(B["x"],details=True)
print("per-degree residuals",errs)
print("thresholds",t)
print("coefficient Gram condition number",ev[-1]/ev[0])
