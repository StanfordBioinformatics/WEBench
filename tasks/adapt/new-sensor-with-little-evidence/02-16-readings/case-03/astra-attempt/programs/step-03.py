# WHY: Infer each pair's sensor parameters from mean/covariance equations under a bounded Gaussian moment model.
import numpy as np
from scipy.special import gammainc, gammaincinv, logsumexp
from scipy.integrate import cumulative_trapezoid
S=np.load('/work/source_arrays.npz')
M=np.load('/work/moments.npz')
C=M['C']; D=M['D']; m=M['mean']; pairs=M['pairs']; mu=S['mu']
n=16; nu=n-1
rng=np.random.default_rng(19276)
N=120000
out={}
np.set_printoptions(precision=5,suppress=True)
for b,ix in enumerate(pairs):
    c=C[np.ix_(ix,ix)]; d=D[np.ix_(ix,ix)]
    ci=np.linalg.inv(c)
    grid=np.linspace(-4*np.pi/9,4*np.pi/9,32769)
    ct=np.cos(grid); st=np.sin(grid)
    R=np.empty((len(grid),2,2))
    R[:,0,0]=ct; R[:,0,1]=-st; R[:,1,0]=st; R[:,1,1]=ct
    rot=np.einsum('tji,jk,tkl->til',R,d,R)
    q=np.einsum('ij,tji->t',ci,rot)
    rate=n*q/2
    lo=gammainc(nu,rate*np.exp(-.8))
    hi=gammainc(nu,rate*np.exp(.8))
    ld=-nu*np.log(rate)+np.log(np.maximum(hi-lo,1e-300))
    density=np.exp(ld-ld.max())
    cdf=np.r_[0,cumulative_trapezoid(density,grid)]
    cdf/=cdf[-1]
    L=np.linalg.cholesky(c/n)
    accepted=[]; total=0; na=0
    while na<N:
        batch=100000
        t=np.interp(rng.random(batch),cdf,grid)
        rate2=np.interp(t,grid,rate)
        plo=gammainc(nu,rate2*np.exp(-.8))
        phi=gammainc(nu,rate2*np.exp(.8))
        v=gammaincinv(nu,plo+rng.random(batch)*(phi-plo))/rate2
        s=-.5*np.log(v)
        u=rng.standard_normal((batch,2))@L.T
        ct=np.cos(t); st=np.sin(t); g=np.exp(s)
        a=mu[ix][None,:]+u
        beta=np.column_stack((m[ix[0]]-g*(ct*a[:,0]-st*a[:,1]),
                              m[ix[1]]-g*(st*a[:,0]+ct*a[:,1])))
        ok=np.all(np.abs(beta)<=1.5,axis=1)
        arr=np.column_stack((t[ok],s[ok],u[ok]))
        accepted.append(arr); na+=len(arr); total+=batch
    pool=np.concatenate(accepted)[:N]
    out['pair%d'%b]=pool
    t=pool[:,0]; s=pool[:,1]; u=pool[:,2:]
    g=np.exp(s); ct=np.cos(t); st=np.sin(t); a=mu[ix]+u
    beta=np.column_stack((m[ix[0]]-g*(ct*a[:,0]-st*a[:,1]),
                          m[ix[1]]-g*(st*a[:,0]+ct*a[:,1])))
    print("pair",b,"acceptance",na/total)
    print(" angle deg q05/50/95:",np.quantile(np.degrees(t),[.05,.5,.95]))
    print(" gain q05/50/95:",np.quantile(g,[.05,.5,.95]))
    print(" beta mean/std:",beta.mean(0),beta.std(0))
np.savez('/work/pair_posterior.npz',**out)
