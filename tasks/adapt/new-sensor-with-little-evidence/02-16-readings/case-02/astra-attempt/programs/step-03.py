# WHY: Infer sensor-transform uncertainty from mean/covariance evidence only.
# The likelihood is a maximum-entropy Gaussian model, not network behavior.
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss
from pathlib import Path

code = r'''
import numpy as np
from scipy.special import ndtr, logsumexp
from numpy.polynomial.legendre import leggauss

D = np.load("/work/evidence.npz")
C, S, mu, m = [D[k] for k in ["source_cov","deploy_cov","mu","deploy_mean"]]
planes = D["planes"].astype(int)
n = 16
limit = 4*np.pi/9
rng = np.random.default_rng(487231)
N = 300000
nt, nl = 480, 320
theta_grid = -limit+(np.arange(nt)+.5)*(2*limit/nt)
lg_grid = -.4+(np.arange(nl)+.5)*(.8/nl)
tt,ll = np.meshgrid(theta_grid,lg_grid,indexing="ij")
t,l = tt.ravel(),ll.ravel()
co,si,g = np.cos(t),np.sin(t),np.exp(l)
q,wq = leggauss(48)
q,wq = 1.5*q,1.5*wq
params = np.zeros((N,24))
Cblock = np.zeros_like(C)
allgrids = {}
for b,ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    s = S[np.ix_(ix,ix)]
    Cblock[np.ix_(ix,ix)] = c
    v00 = g*g*(co*co*c[0,0]-2*co*si*c[0,1]+si*si*c[1,1])
    v11 = g*g*(si*si*c[0,0]+2*co*si*c[0,1]+co*co*c[1,1])
    v01 = g*g*(co*si*(c[0,0]-c[1,1])+(co*co-si*si)*c[0,1])
    det = v00*v11-v01*v01
    trace = (v11*s[0,0]+v00*s[1,1]-2*v01*s[0,1])/det
    d0 = m[ix[0]]-g*(co*mu[ix[0]]-si*mu[ix[1]])
    d1 = m[ix[1]]-g*(si*mu[ix[0]]+co*mu[ix[1]])
    sd0 = np.sqrt(v00/n)
    slope = v01/v00
    sd1c = np.sqrt(det/v00/n)
    rectprob = np.empty_like(t)
    for start in range(0,len(t),4000):
        sl = slice(start,start+4000)
        xx = (q[None,:]-d0[sl,None])/sd0[sl,None]
        cm = d1[sl,None]+slope[sl,None]*(q[None,:]-d0[sl,None])
        pc = ndtr((1.5-cm)/sd1c[sl,None])-ndtr((-1.5-cm)/sd1c[sl,None])
        dens = np.exp(-.5*xx*xx)/(np.sqrt(2*np.pi)*sd0[sl,None])
        rectprob[sl] = (dens*pc)@wq
    logp = -.5*(n-1)*np.log(det)-.5*n*trace+np.log(np.maximum(rectprob,1e-300))
    prob = np.exp(logp-logsumexp(logp))
    choices = rng.choice(len(t),size=N,p=prob)
    params[:,b] = t[choices]
    params[:,6+b] = l[choices]
    # Exact rejection sampling of each conditional bivariate offset.
    unresolved = np.arange(N)
    attempts = 0
    while len(unresolved):
        k = choices[unresolved]
        e0,e1 = rng.normal(size=(2,len(unresolved)))
        z0 = d0[k]+sd0[k]*e0
        z1 = d1[k]+slope[k]*sd0[k]*e0+sd1c[k]*e1
        ok = (np.abs(z0)<=1.5)&(np.abs(z1)<=1.5)
        ids = unresolved[ok]
        params[ids,12+ix[0]] = z0[ok]
        params[ids,12+ix[1]] = z1[ok]
        unresolved = unresolved[~ok]
        attempts += 1
        if attempts>100000:
            raise RuntimeError("Unexpected rejection sampling difficulty")
    print("pair",b,"posterior angle(deg):",np.sum(prob*t)*180/np.pi,
          "sd:",np.sqrt(np.sum(prob*(t-np.sum(prob*t))**2))*180/np.pi,
          "mean log gain:",np.sum(prob*l),"beta sampling rounds:",attempts,flush=True)
    allgrids[f"prob{b}"] = prob.reshape(nt,nl)
    allgrids[f"rectangle{b}"] = rectprob.reshape(nt,nl)
np.savez("/work/pair_grids.npz",theta=theta_grid,loggain=lg_grid,**allgrids)
# Correct the independent-pair proposal using the full supplied covariance.
Delta = np.linalg.inv(C)-np.linalg.inv(Cblock)
logweight = np.empty(N)
for start in range(0,N,5000):
    p = params[start:start+5000]
    B = np.zeros((len(p),12,12))
    for b,(i,j) in enumerate(planes):
        c = np.cos(p[:,b])*np.exp(-p[:,6+b])
        s = np.sin(p[:,b])*np.exp(-p[:,6+b])
        B[:,i,i]=B[:,j,j]=c
        B[:,i,j]=s
        B[:,j,i]=-s
    transformed_S = B @ S @ B.transpose(0,2,1)
    residual = np.einsum("nij,nj->ni",B,m-p[:,12:])-mu
    logweight[start:start+len(p)] = -.5*n*(
        np.einsum("ij,nji->n",Delta,transformed_S)+
        np.einsum("ni,ij,nj->n",residual,Delta,residual))
weights = np.exp(logweight-logsumexp(logweight))
print("Importance ESS:",1/np.sum(weights**2),"of",N,flush=True)
np.savez("/work/transform_posterior.npz",params=params,logweight=logweight,weights=weights)
'''
Path("/work/infer_transform.py").write_text(code)
exec(compile(code,"/work/infer_transform.py","exec"))
