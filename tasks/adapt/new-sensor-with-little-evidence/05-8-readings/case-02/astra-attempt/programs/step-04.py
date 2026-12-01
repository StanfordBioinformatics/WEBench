# WHY: Integrate the full-covariance correction to the pairwise calibration
# posterior. Only calibration parameters are sampled; no sensor cases or
# network outputs are generated or evaluated.
import numpy as np
from scipy.special import ndtr, ndtri
F=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
Q=np.load("/work/calibration_quadrature.npz")
C,S,m=T["C"],T["S"],T["m"]
mu=F["mu"]; planes=F["planes"].astype(int)
rng=np.random.default_rng(182731)
N=524288
theta=np.empty((N,6)); ell=np.empty((N,6))
beta=np.empty((N,12))
A=np.empty((N,6,2,2)); Ai=np.empty_like(A)
C0=np.zeros_like(C)
for b,idx in enumerate(planes):
    C0[np.ix_(idx,idx)]=C[np.ix_(idx,idx)]
    k=np.searchsorted(np.cumsum(Q[f"prob{b}"]),rng.random(N))
    k=np.minimum(k,len(Q["theta"])-1)
    theta[:,b]=Q["theta"][k]; ell[:,b]=Q["ell"][k]
    A[:,b]=Q["A"][k]; Ai[:,b]=Q["Ai"][k]
    d=Q[f"delta{b}"][k]; H=Q[f"H{b}"][k]
    ss=np.sqrt(np.diagonal(H,axis1=1,axis2=2))
    masses=ndtr((1.5-d)/ss)-ndtr((-1.5-d)/ss)
    flip=masses[:,0]>masses[:,1]
    d0=np.where(flip,d[:,1],d[:,0])
    d1=np.where(flip,d[:,0],d[:,1])
    v0=np.where(flip,H[:,1,1],H[:,0,0])
    v1=np.where(flip,H[:,0,0],H[:,1,1])
    cov=H[:,0,1]
    s0=np.sqrt(v0); coef=cov/v0
    sc=np.sqrt(v1-cov**2/v0)
    low0=ndtr((-1.5-d0)/s0)
    mass0=ndtr((1.5-d0)/s0)-low0
    vals=np.empty((N,2))
    pending=np.arange(N)
    rounds=0
    while len(pending):
        j=pending
        u=low0[j]+rng.random(len(j))*mass0[j]
        x0=d0[j]+s0[j]*ndtri(np.clip(u,1e-15,1-1e-15))
        cm=d1[j]+coef[j]*(x0-d0[j])
        low=ndtr((-1.5-cm)/sc[j])
        mass=ndtr((1.5-cm)/sc[j])-low
        accept=rng.random(len(j))<mass
        ja=j[accept]
        vals[ja,0]=x0[accept]
        u1=low[accept]+rng.random(len(ja))*mass[accept]
        vals[ja,1]=cm[accept]+sc[ja]*ndtri(np.clip(u1,1e-15,1-1e-15))
        pending=j[~accept]
        rounds+=1
        if rounds>20000:
            raise RuntimeError("Truncated Gaussian sampler did not finish")
    vals[flip]=vals[flip,::-1]
    beta[:,idx]=vals
    print("pair",b,"truncation sampling rounds",rounds)

Qdiff=np.linalg.inv(C)-np.linalg.inv(C0)
trace=np.zeros(N)
for b,ib in enumerate(planes):
    for c in range(b+1):
        ic=planes[c]
        sbc=S[np.ix_(ib,ic)]
        qbc=Qdiff[np.ix_(ib,ic)]
        term=np.einsum("nij,jk,nlk,il->n",Ai[:,b],sbc,Ai[:,c],qbc,optimize=True)
        trace+=(1 if b==c else 2)*term
emean=np.empty((N,12))
center=np.empty((N,12))
for b,idx in enumerate(planes):
    emean[:,idx]=np.einsum("nij,nj->ni",Ai[:,b],m[idx]-beta[:,idx])-mu[idx]
    center[:,idx]=np.einsum("nij,j->ni",A[:,b],mu[idx])+beta[:,idx]
logw=-4*(trace+np.einsum("ni,ij,nj->n",emean,Qdiff,emean,optimize=True))
w=np.exp(logw-logw.max()); w/=w.sum()
print("importance effective sample size",1/(w@w),"of",N)
for b,idx in enumerate(planes):
    th=theta[:,b]; lg=ell[:,b]
    mt=w@th; ml=w@lg
    print("pair",b,
          "angle mean/sd deg",np.rad2deg([mt,np.sqrt(w@(th-mt)**2)]),
          "P(angle>0)",w[th>0].sum(),
          "loggain mean/sd",ml,np.sqrt(w@(lg-ml)**2),
          "beta mean",w@beta[:,idx])
    if b==5:
        for mask in [th<0,th>0]:
            wc=w*mask; wc/=wc.sum()
            print("  branch angle mean/sd deg",
                  np.rad2deg([wc@th,np.sqrt(wc@(th-wc@th)**2)]),
                  "branch loggain",wc@lg,
                  "branch beta",wc@beta[:,idx])

EA=np.zeros((12,12)); EACAT=np.empty((12,12))
for b,ib in enumerate(planes):
    EA[np.ix_(ib,ib)]=np.einsum("n,nij->ij",w,A[:,b])
    for c in range(b+1):
        ic=planes[c]
        block=np.einsum("n,nij,jk,nlk->il",w,A[:,b],C[np.ix_(ib,ic)],A[:,c],optimize=True)
        EACAT[np.ix_(ib,ic)]=block
        EACAT[np.ix_(ic,ib)]=block.T
eta=w@center
center_cov=(center-eta).T@(w[:,None]*(center-eta))
V=EACAT+center_cov
B=np.linalg.solve(V,EA@C).T
residual=C-B@EA@C
print("predictive center",eta)
print("whitened residual eigenvalues",
      np.linalg.eigvalsh(F["P"]@residual@F["P"].T))
print("predictive covariance eigenvalues",np.linalg.eigvalsh(V))
np.savez("/work/calibration_draws.npz",theta=theta,ell=ell,beta=beta,w=w)
np.savez("/work/calibration_moments.npz",EA=EA,EACAT=EACAT,eta=eta,
         center_cov=center_cov,V=V,B=B,residual=residual)
