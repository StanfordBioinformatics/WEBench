# WHY: Refine bounded sensor inference using the full source covariance and
# deployment summaries, then compute affine-correction moments. No network runs.
import numpy as np
from scipy.special import logsumexp
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
T=np.load("/work/pair_posterior.npz")
planes=D["planes"].astype(int); order=planes.ravel()
mu=D["mu"][order]; m=M["m"][order]
C=M["C"][np.ix_(order,order)]; S=M["S"][np.ix_(order,order)]
K=np.linalg.inv(C); K0=np.zeros((12,12))
for b in range(6):
    ix=slice(2*b,2*b+2); K0[ix,ix]=np.linalg.inv(C[ix,ix])
Kd=K-K0
N=600000; rng=np.random.default_rng(81237)
ids=np.empty((N,6),dtype=np.int32)
beta=np.empty((N,6,2))
nodes=T["beta_nodes"]; logbw=np.log(T["beta_weights"])
for b in range(6):
    ids[:,b]=rng.choice(len(T["theta"]),size=N,p=T["prob"][b])
    Q=T["Q"][b]; delta=T["delta"][b]
    chosen=np.argsort(ids[:,b])
    vals,starts,counts=np.unique(ids[:,b][chosen],return_index=True,return_counts=True)
    for start in range(0,len(vals),128):
        vv=vals[start:start+128]
        r=nodes[None,:,:]-delta[vv,None,:]
        ll=-4*np.einsum("nbi,nij,nbj->nb",r,Q[vv],r)+logbw[None,:]
        ll-=logsumexp(ll,axis=1)[:,None]
        cdf=np.cumsum(np.exp(ll),axis=1); cdf[:,-1]=1
        for j,v in enumerate(vv):
            st=starts[start+j]; ct=counts[start+j]
            target=chosen[st:st+ct]
            bi=np.searchsorted(cdf[j],rng.random(ct))
            beta[target,b]=nodes[bi]
    print("sampled pair",b,flush=True)
logw=np.zeros(N)
for st in range(0,N,10000):
    sl=slice(st,min(N,st+10000))
    BB=T["B"][ids[sl]]
    r=np.einsum("nbij,nbj->nbi",BB,m.reshape(1,6,2)-beta[sl])-mu.reshape(1,6,2)
    rr=r.reshape(-1,12)
    val=np.einsum("ni,ij,nj->n",rr,Kd,rr)
    for b in range(6):
        ib=slice(2*b,2*b+2)
        for c in range(b,6):
            ic=slice(2*c,2*c+2)
            block=np.einsum("nia,ab,njb->nij",BB[:,b],S[ib,ic],BB[:,c])
            val+=(1 if b==c else 2)*np.einsum("nij,ij->n",block,Kd[ib,ic])
    logw[sl]=-4*val
w=np.exp(logw-logsumexp(logw))
print("joint importance ESS",1/np.sum(w*w),"of",N,"max weight",w.max())
theta=T["theta"][ids]; lg=T["loggain"][ids]
for b in range(6):
    tm=w@theta[:,b]; lm=w@lg[:,b]
    ts=np.sqrt(w@((theta[:,b]-tm)**2))
    ls=np.sqrt(w@((lg[:,b]-lm)**2))
    print("pair",b,"theta mean,sd deg",np.rad2deg([tm,ts]),
          "P(theta<0)",w@(theta[:,b]<0),"loggain",[lm,ls],
          "beta",w@beta[:,b])
AA=T["A"][ids]; BB=T["B"][ids]
a_blocks=np.einsum("n,nbij->bij",w,AA)
b_blocks=np.einsum("n,nbij->bij",w,BB)
bbeta=np.einsum("n,nbij,nbj->bi",w,BB,beta).ravel()
q=(np.einsum("nbij,bj->nbi",AA,mu.reshape(6,2))+beta).reshape(N,12)
predmean=w@q
mean_cov=(q.T*w)@q-np.outer(predmean,predmean)
signal_cov=np.zeros((12,12))
abar=np.zeros((12,12)); bbar=np.zeros((12,12))
for b in range(6):
    ib=slice(2*b,2*b+2); abar[ib,ib]=a_blocks[b]; bbar[ib,ib]=b_blocks[b]
    for c in range(6):
        ic=slice(2*c,2*c+2)
        signal_cov[ib,ic]=np.einsum("n,nia,ab,njb->ij",w,AA[:,b],C[ib,ic],AA[:,c])
predcov=signal_cov+mean_cov
H=C@abar.T@np.linalg.inv(predcov)
E=C-H@abar@C
E=(E+E.T)/2
print("posterior predictive mean",predmean[np.argsort(order)])
print("conditional source-error covariance eigenvalues",np.linalg.eigvalsh(E))
np.savez_compressed("/work/joint_posterior.npz",theta=theta,loggain=lg,beta=beta,weight=w)
# Reorder all final statistics into the original coordinate indexing.
inv=np.argsort(order)
np.savez("/work/joint_moments.npz",
    abar=abar[np.ix_(inv,inv)],bbar=bbar[np.ix_(inv,inv)],
    bbeta=bbeta[inv],predmean=predmean[inv],
    predcov=predcov[np.ix_(inv,inv)],mean_cov=mean_cov[np.ix_(inv,inv)],
    signal_cov=signal_cov[np.ix_(inv,inv)],
    H=H[np.ix_(inv,inv)],E=E[np.ix_(inv,inv)])
