# WHY: Assemble the joint tensor construction, including attention approximation, head curvature, and affine darkening.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_joint.npz"); B=np.load("/work/bottleneck_joint.npz")
k6=conv_operator(Z["conv6_w"])
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
mc=np.zeros((1024,1024))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localpre=np.empty((64,128,128))
for col in range(8):
    pos=np.arange(8)*8+col
    cc=np.kron(B["C5channel"],B["R5"][np.ix_(pos,pos)])
    sc=B["scale5"][:,pos].reshape(-1); cc*=sc[:,None]*sc[None,:]
    cv=(mc@cc@mc.T).reshape(128,8,128,8)
    for row in range(8): localpre[row*8+col]=cv[:,row,:,row]
stdlocal=np.sqrt(np.maximum(np.diagonal(localpre,axis1=1,axis2=2).T,1e-9))
meanlocal,varlocal=moments(beta6,stdlocal)
localpost=np.empty_like(localpre)
for p in range(64):
    cf=coeff(beta6[:,p],stdlocal[:,p])
    localpost[p]=tensor_gram(cf,cf,localpre[p]/(stdlocal[:,p,None]*stdlocal[None,:,p]))
    ix=np.arange(128)
    localpost[p,ix,ix]+=np.maximum(varlocal[:,p]-np.diag(localpost[p]),0)
q=Z["attn_q"]
score=q@meanlocal+.5*np.einsum("i,pij,j->p",q,localpost,q)
attention=np.exp(score-score.max()); attention/=attention.sum()
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]; betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho6=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
safe=np.maximum(stdlocal,rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
g6=tensor_gram(sourcecf,sourcecf,rho6)
localcov=np.einsum("p,pij->ij",attention,localpost)
rescov=localcov-g6; rescov=(rescov+rescov.T)/2
ev,eu=np.linalg.eigh(rescov); rescov=(eu*np.maximum(ev,0))@eu.T
tilt=rescov@q
mean6=np.maximum(meanlocal@attention+tilt,1e-5)
fc=Z["fc1_w"]; co=Z["fc2_w"]-Z["fc2_w"].mean(0)
mufc=fc@mean6+Z["fc1_b"]
sfc=np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",fc,g6,fc),0)),
                .3*np.linalg.norm(fc,axis=1))
gate=ndtr(mufc/sfc)
head=co@(gate[:,None]*fc)
headb=co@(gate*Z["fc1_b"]+sfc*phi(mufc/sfc))+Z["fc2_b"]-Z["fc2_b"].mean()
constant=headb+head@mean6
noise6=np.sqrt(np.maximum(np.sum(attention[None,:]*(safe*safe-rawsig[:,None]**2+
                 (beta6-betapool[:,None])**2),axis=1),0))
lfc=fc@((sourcecf[0]/rawsig)[:,None]*l6)
rawfc=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",lfc,B["G44"],lfc),1e-10))
sfc=np.maximum(sfc,rawfc)
corrfc=coeff(mufc,sfc)
for n in range(ORDER): corrfc[n]*=(rawfc/sfc)**(n+1)
corrfc[0]=0
incoming=np.vstack([l6,lfc]); premean=np.r_[betapool,mufc]; raw=np.r_[rawsig,rawfc]
noise=np.r_[noise6,np.sqrt(np.maximum(sfc*sfc-rawfc*rawfc,0))]
gram=incoming@B["G44"]@incoming.T
rho=np.clip(gram/(raw[:,None]*raw[None,:]),-1,1)
targetcoeff=np.stack([np.hstack([head*sourcecf[n][None,:],co*corrfc[n][None,:]])
                      for n in range(ORDER)])
knots=np.array([-2.,-1.,0.,1.,2.]); directions=np.repeat(np.arange(256),5)
shifts=(noise[:,None]*knots).reshape(-1)
cb=premean[directions]+shifts; cs=raw[directions]; ccf=coeff(cb,cs)
gc=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=np.zeros((10,1280)); targetgram=np.zeros((10,10))
power=np.ones((256,256)); pc=np.ones((256,1280))
for n in range(ORDER):
    power*=rho; pc*=rho[:,directions]
    cross+=(targetcoeff[n]@pc)*ccf[n][None,:]
    targetgram+=targetcoeff[n]@power@targetcoeff[n].T
reg=.001*np.mean(np.diag(gc))
work=gc+reg*np.eye(1280); rem=cross.copy(); used=np.zeros(1280,bool); chosen=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    scores=np.sum(rem*rem,axis=0)/diag; scores[used]=-np.inf
    j=int(np.argmax(scores)); chosen.append(j); used[j]=True
    col=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*col[None,:]/diag[j]
    work-=col[:,None]*col[None,:]/diag[j]
chosen=np.array(chosen)
readout=solve(gc[np.ix_(chosen,chosen)]+reg*np.eye(48),cross[:,chosen].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=incoming[directions[chosen]]; f1b=cb[chosen]-f1w@B["m4"]
f2b=constant-readout@means[chosen]
err=targetgram-2*readout@cross[:,chosen].T+readout@gc[np.ix_(chosen,chosen)]@readout.T
ans={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans.update(c4_w=B["c4_w"],c4_b=B["c4_b"],f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
original=ans["c1_w"].copy()
ans["c1_w"]=original*IM["alpha"][None,:,None,None]
ans["c1_b"]+=average_kernel(original.reshape(16,3,9),
    grid(range(-1,2),range(-1,2)),64,2)@IM["delta"]
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[chosen],knots=knots[chosen%5],
         coefficient_residual=np.trace(err)/np.trace(targetgram))
np.savez("/work/head_joint_stats.npz",attention=attention,mean6=mean6,gate=gate,head=head,
         headb=headb,tilt=tilt,sourcecf=sourcecf,l6=l6,lfc=lfc,rawsig=rawsig,noise=noise,
         premean=premean,incoming=incoming,rho=rho,targetcoeff=targetcoeff,constant=constant)
print("head tensor residual",float(np.trace(err)/np.trace(targetgram)))
print("f1 source-conv6 / source-fc1 direction counts",
      np.sum(directions[chosen]<128),np.sum(directions[chosen]>=128))
print("attention range",attention.min(),attention.max(),"tilt range",tilt.min(),tilt.max())
print("parameters",sum(v.size for v in ans.values()),"finite",all(np.isfinite(v).all() for v in ans.values()))
