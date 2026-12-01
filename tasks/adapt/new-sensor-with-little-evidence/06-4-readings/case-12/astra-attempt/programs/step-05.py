# WHY: Incorporate full source covariance into sensor-parameter integration using summary-statistic likelihood ratios.
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp
from pathlib import Path
script = r'''
import numpy as np
from scipy.special import ndtr, ndtri
def draw(N, seed):
    rng=np.random.default_rng(seed)
    e=np.load("/work/evidence.npz"); s=np.load("/work/source.npz"); d=np.load("/work/summaries.npz")
    pairs=e["planes"].astype(int); order=pairs.ravel()
    C=e["C"][np.ix_(order,order)]; S=d["scatter"][np.ix_(order,order)]
    m=d["mean"][order].reshape(6,2); mu=s["mu"][order].reshape(6,2)
    DQ=np.linalg.inv(C)
    for j in range(6):
        DQ[2*j:2*j+2,2*j:2*j+2]-=np.linalg.inv(C[2*j:2*j+2,2*j:2*j+2])
    T=np.empty((N,6)); U=T.copy(); beta=np.empty((N,6,2)); B=np.empty((N,6,2,2))
    for j in range(6):
        tab=np.load(f"/work/pair{j}.npz")
        ix=rng.choice(len(tab["prob"]),size=N,p=tab["prob"])
        T[:,j]=tab["theta"][ix]; U[:,j]=tab["loggain"][ix]; B[:,j]=tab["B"][ix]
        cdf=np.cumsum(tab["beta1_mass"][ix],axis=1)
        k=(rng.random(N)[:,None]>cdf).sum(1).clip(0,cdf.shape[1]-1)
        beta[:,j,0]=tab["beta1_nodes"][k]
        bc=tab["beta_center"][ix]; V=tab["V"][ix]
        cm=bc[:,1]+V[:,1,0]/V[:,0,0]*(beta[:,j,0]-bc[:,0])
        sd=np.sqrt((V[:,1,1]-V[:,1,0]**2/V[:,0,0])/4)
        lo=(-1.5-cm)/sd; hi=(1.5-cm)/sd; q=rng.random(N)
        pos=lo>0
        z=np.empty(N)
        p=ndtr(lo[~pos])+q[~pos]*(ndtr(hi[~pos])-ndtr(lo[~pos]))
        z[~pos]=ndtri(np.clip(p,1e-300,1-1e-16))
        p=ndtr(-lo[pos])-q[pos]*(ndtr(-lo[pos])-ndtr(-hi[pos]))
        z[pos]=-ndtri(np.clip(p,1e-300,1-1e-16))
        beta[:,j,1]=cm+sd*z
    corr=np.zeros(N)
    for j in range(6):
        for k in range(j,6):
            sg=S[2*j:2*j+2,2*k:2*k+2]
            dg=DQ[2*j:2*j+2,2*k:2*k+2]
            r=np.einsum("nij,jk,nlk->nil",B[:,j],sg,B[:,k],optimize=True)
            corr+=(1 if j==k else 2)*np.einsum("ij,nij->n",dg,r)
    r=(np.einsum("nbij,nbj->nbi",B,m[None,:,:]-beta)-mu[None,:,:]).reshape(N,12)
    corr+=4*np.einsum("ni,ij,nj->n",r,DQ,r,optimize=True)
    return T,U,beta,-.5*corr
if __name__=="__main__":
    T,U,beta,lw=draw(300000,117031)
    w=np.exp(lw-lw.max()); w/=w.sum()
    print("importance ESS",1/(w@w),"max normalized weight",w.max())
    for j in range(6):
        tm=w@T[:,j]; ts=np.sqrt(w@(T[:,j]-tm)**2)
        um=w@U[:,j]; us=np.sqrt(w@(U[:,j]-um)**2)
        bm=np.einsum("n,ni->i",w,beta[:,j]); bs=np.sqrt(np.einsum("n,ni->i",w,(beta[:,j]-bm)**2))
        print("pair",j,"theta deg mean/sd",tm*180/np.pi,ts*180/np.pi,
              "loggain mean/sd",um,us,"beta mean",bm,"beta sd",bs)
    np.savez("/work/posterior_samples.npz",theta=T,loggain=U,beta=beta,logweight=lw)
'''
Path("/work/posterior.py").write_text(script)
exec(compile(script,"/work/posterior.py","exec"))
