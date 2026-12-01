# WHY: Implement covariance-weighted parameter merging and construct a two-stage local patch front end without evaluating inputs.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from pathlib import Path
helper = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial

def spatial_cov(coords1,coords2,c):
    dist=((coords1[:,None,:]-coords2[None,:,:])**2).sum(2)
    ans=np.zeros((3*len(coords1),3*len(coords2)))
    coef=c["cov_coef"].reshape(len(c["cov_colors"]),-1)
    for color,cs in zip(c["cov_colors"],coef):
        sk=np.zeros_like(dist,dtype=float)
        for ell,alpha in zip(c["cov_lengths"],cs):
            if alpha:
                sk+=alpha*((dist==0) if ell==0 else np.exp(-dist/(2*ell*ell)))
        ans+=np.kron(np.outer(color,color),sk)
    return ans

def rstats(beta,sigma):
    sigma=np.maximum(sigma,1e-10)
    a=beta/sigma
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    d=ndtr(a)
    mean=sigma*phi+beta*d
    var=(sigma*sigma+beta*beta)*d+beta*sigma*phi-mean*mean
    return mean,np.maximum(var,1e-12),d

def rcov(cov,beta,sigma,diag=False):
    sigma=np.maximum(sigma,1e-10)
    rho=np.clip(cov/np.outer(sigma,sigma),-1,1)
    a=beta/sigma
    phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
    ans=np.outer(sigma*ndtr(a),sigma*ndtr(a))*rho
    power=rho.copy()
    for n in range(2,19):
        power=power*rho
        h=sigma*phi*eval_hermitenorm(n-2,-a)
        ans+=np.outer(h,h)*power/factorial(n)
    if diag:
        np.fill_diagonal(ans,rstats(beta,sigma)[1])
    return ans

def merge_rows(X,metric,k,importance=None,iters=60):
    # Positive-ray clustering of affine parameter rows.
    metric=(metric+metric.T)/2
    ev,Q=np.linalg.eigh(metric)
    L=Q*np.sqrt(np.maximum(ev,1e-10))
    Z=X@L
    norm=np.maximum(np.linalg.norm(Z,axis=1),1e-12)
    N=Z/norm[:,None]
    if importance is None: importance=np.ones(len(X))
    imp=np.maximum(importance,1e-6)
    weight=(imp*norm)**2
    # Deterministic, weighted farthest-point initialization.
    ids=[int(np.argmax(weight))]
    best=N@N[ids[0]]
    for j in range(1,k):
        score=weight*(1-np.maximum(best,0)**2)
        score[ids]=-1
        ids.append(int(np.argmax(score)))
        best=np.maximum(best,N@N[ids[-1]])
    centers=N[ids].copy()
    label=np.zeros(len(X),int)
    for it in range(iters):
        sims=N@centers.T
        new=sims.argmax(1)
        if it and np.array_equal(new,label): break
        label=new
        for j in range(k):
            idsj=np.flatnonzero(label==j)
            if len(idsj):
                # An average of positive-aligned directions stays in their cone.
                v=(weight[idsj,None]*N[idsj]).sum(0)
                centers[j]=v/max(np.linalg.norm(v),1e-12)
            else:
                loss=weight*(1-np.maximum(sims.max(1),0)**2)
                ii=int(np.argmax(loss))
                centers[j]=N[ii]
                label[ii]=j
    R=np.zeros((k,X.shape[1]))
    for j in range(k):
        idsj=np.flatnonzero(label==j)
        if len(idsj):
            v=(weight[idsj,None]*X[idsj]/norm[idsj,None]).sum(0)
            v/=max(np.sqrt(v@metric@v),1e-12)
            R[j]=v
    cross=(X@metric)@R.T
    labels=cross.argmax(1) # R has unit metric norm.
    C=np.zeros((len(X),k))
    C[np.arange(len(X)),labels]=np.maximum(cross[np.arange(len(X)),labels],0)
    err=np.sum((imp[:,None]*(Z-C@(R@L)))**2)/np.sum((imp[:,None]*Z)**2)
    return R,C,float(err)
'''
Path("/work/weight_design.py").write_text(helper)
import sys
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rstats,rcov,merge_rows
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_calibration.npz")
paths=np.load("/work/collapse_paths.npz")
patch=np.array([(r,s) for r in range(8) for s in range(8)])
ext=np.array([(r,s) for r in range(-3,12) for s in range(-2,11)])
S=spatial_cov(patch,patch,c)
Sep=spatial_cov(ext,patch,c)
T=cho_solve(cho_factor(S+0.005*np.eye(192)),Sep.T).T
# Pixels actually in the patch are retained exactly.
ep={tuple(z):j for j,z in enumerate(ext)}
for ch in range(3):
    for j,z in enumerate(patch):
        T[ch*len(ext)+ep[tuple(z)]]=0
        T[ch*len(ext)+ep[tuple(z)],ch*64+j]=1
sites=[(r,s) for r in range(-2,11,2) for s in range(0,9,2)]
site_index={p:j for j,p in enumerate(sites)}
Fext=np.zeros((len(sites)*32,3*len(ext)))
for site,(r,s) in enumerate(sites):
    for ch in range(3):
        for a in range(3):
            for b in range(5):
                Fext[site*32:(site+1)*32,ch*len(ext)+ep[(r+a-1,s+b-2)]]+=w["conv1_w"][:,ch,a,b]
F=Fext@T
channels1=np.tile(np.arange(32),len(sites))
beta1=c["beta1"][channels1]
X1=np.c_[F,beta1]
outs=[(2,2),(2,6),(6,2),(6,6)]
B=np.zeros((256,len(sites)*32))
for p,(r,s) in enumerate(outs):
    for a in range(5):
        for b in range(3):
            j=site_index[(r+2*(a-2),s+2*(b-1))]
            B[p*64:(p+1)*64,j*32:(j+1)*32]+=w["conv2_w"][:,:,a,b]
sens=np.linalg.norm(paths["H6"],axis=0)
sens=np.sqrt(0.5+0.5*(sens/sens.mean())**2)
importance1=np.sqrt(((np.tile(sens,4)[:,None]*B)**2).sum(0))
metric1=np.zeros((193,193));metric1[:192,:192]=S;metric1[-1,-1]=1
R1,C1,err1=merge_rows(X1,metric1,128,importance1)
# Rescale representatives to unit preactivation standard deviation; homogeneity preserves the map.
s1=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R1[:,:192],S,R1[:,:192]),1e-10))
R1/=s1[:,None]; C1*=s1[None,:]
E=R1[:,:192]; betaE=R1[:,-1]
rgbvec=np.repeat(c["rgbmean"],64)
P0=betaE-E@rgbvec
covpre=E@S@E.T
sigE=np.sqrt(np.maximum(np.diag(covpre),1e-12))
muE,varE,_=rstats(betaE,sigE)
Ct=rcov(covpre,betaE,sigE,True)
A2=B@C1
beta2=np.tile(c["beta2"],4)
sig2=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",A2,Ct,A2),1e-12))
targetsig=np.tile(c["sigma2"],4)
# Match the folded-BN scale estimate with a conservative geometric-mean gain.
gain=np.clip(np.sqrt(targetsig/sig2),0.65,1.7)
A2*=gain[:,None]
X2=np.c_[A2,beta2]
metric2=np.zeros((129,129));metric2[:128,:128]=Ct;metric2[-1,-1]=1
R2,C2,err2=merge_rows(X2,metric2,128,np.tile(sens,4))
s2=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",R2[:,:128],Ct,R2[:,:128]),1e-10))
R2/=s2[:,None];C2*=s2[None,:]
M=R2[:,:128]; betaM=R2[:,-1]
m=betaM-M@muE
preM=M@Ct@M.T
sigM=np.sqrt(np.diag(preM))
muU,varU,_=rstats(betaM,sigM)
S2=np.zeros((64,256))
for p in range(4): S2[:,p*64:(p+1)*64]=np.eye(64)/4
decode=S2@C2
offset=c["mean2"]-decode@muU
np.savez("/work/local_front.npz",E=E,P=np.tile(P0,(64,1)),M=M,m=m,
         betaE=betaE,betaM=betaM,muE=muE,muU=muU,Ct=Ct,S=S,
         decode=decode,offset=offset,sigE=sigE,sigM=sigM,
         varU=varU,err1=err1,err2=err2)
print("first-stage relative weighted parameter error:",err1)
print("second-stage relative weighted parameter error:",err2)
print("conv2 scale compensation range:",np.quantile(gain,[0,.25,.5,.75,1]))
print("decoder singular values:",np.linalg.svd(decode,compute_uv=False)[:12])
print("front-end tensor norms:",{k:float(np.linalg.norm(v)) for k,v in [("E",E),("M",M),("P",P0),("m",m)]})
