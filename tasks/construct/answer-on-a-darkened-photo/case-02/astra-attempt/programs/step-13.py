# WHY: Add fc1 curvature through tensor composition, then decompose the combined class tensors into the 48 f1 units.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
B=np.load("/work/bottleneck.npz"); HD=np.load("/work/head_design.npz")
k6=conv_operator(Z["conv6_w"])
attention=HD["attention"]
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
mc=np.zeros((1024,1024))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localvar=np.zeros((128,64))
for col in range(8):
    pos=np.arange(8)*8+col
    cc=np.kron(B["C5channel"],B["R5"][np.ix_(pos,pos)])
    sc=B["scale5"][:,pos].reshape(-1); cc*=sc[:,None]*sc[None,:]
    localvar[:,pos]=np.diag(mc@cc@mc.T).reshape(128,8)
safe=np.maximum(np.sqrt(np.maximum(localvar,1e-9)),rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
fc=Z["fc1_w"]
mufc=fc@HD["mean6"]+Z["fc1_b"]
sfc=np.maximum(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",fc,HD["G6"],fc),0)),
                .3*np.linalg.norm(fc,axis=1))
lfc=fc@((sourcecf[0]/rawsig)[:,None]*l6)
rawfc=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",lfc,B["G44"],lfc),1e-10))
sfc=np.maximum(sfc,rawfc)
corrfc=coeff(mufc,sfc)
for n in range(ORDER): corrfc[n]*=(rawfc/sfc)**(n+1)
corrfc[0]=0  # The affine term is already present in the folded head.
incoming=np.vstack([l6,lfc])
premean=np.r_[betapool,mufc]
raw=np.r_[rawsig,rawfc]
noise=np.r_[HD["noise"],np.sqrt(np.maximum(sfc*sfc-rawfc*rawfc,0))]
gram=incoming@B["G44"]@incoming.T
rho=np.clip(gram/(raw[:,None]*raw[None,:]),-1,1)
co=Z["fc2_w"]-Z["fc2_w"].mean(0)
targetcoeff=np.stack([np.hstack([HD["head"]*sourcecf[n][None,:],
                                co*corrfc[n][None,:]]) for n in range(ORDER)])
knots=np.array([-2.,-1.,0.,1.,2.])
directions=np.repeat(np.arange(256),5)
shifts=(noise[:,None]*knots).reshape(-1)
cb=premean[directions]+shifts; cs=raw[directions]
ccf=coeff(cb,cs)
gc=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=np.zeros((10,len(directions)))
targetgram=np.zeros((10,10)); corrgram=np.zeros((10,10))
power=np.ones((256,256)); pc=np.ones((256,len(directions)))
for n in range(ORDER):
    power*=rho
    pc*=rho[:,directions]
    cross+=(targetcoeff[n]@pc)*ccf[n][None,:]
    targetgram+=targetcoeff[n]@power@targetcoeff[n].T
    corrgram+=targetcoeff[n,:,128:]@power[128:,128:]@targetcoeff[n,:,128:].T
reg=.001*np.mean(np.diag(gc))
work=gc+reg*np.eye(len(gc)); rem=cross.copy()
used=np.zeros(len(gc),bool); selected=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    score=np.sum(rem*rem,axis=0)/diag; score[used]=-np.inf
    j=int(np.argmax(score)); selected.append(j); used[j]=True
    column=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*column[None,:]/diag[j]
    work-=column[:,None]*column[None,:]/diag[j]
selected=np.array(selected)
readout=solve(gc[np.ix_(selected,selected)]+reg*np.eye(48),
              cross[:,selected].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=incoming[directions[selected]]
f1b=cb[selected]-f1w@B["m4"]
constant=HD["headb"]+HD["head"]@HD["mean6"]
f2b=constant-readout@means[selected]
err=targetgram-2*readout@cross[:,selected].T+readout@gc[np.ix_(selected,selected)]@readout.T
print("curvature tensor energy / total",float(np.trace(corrgram)/np.trace(targetgram)))
print("combined class coefficient residual",float(np.trace(err)/np.trace(targetgram)))
print("f1 unit counts: conv6-derived / fc1-derived",
      np.sum(directions[selected]<128),np.sum(directions[selected]>=128))
old=np.load("/work/answer.npz"); ans={k:old[k].copy() for k in old.files}
ans.update(f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[selected],knots=knots[selected%5],
         coefficient_residual=np.trace(err)/np.trace(targetgram))
np.savez("/work/head_tensor_basis.npz",incoming=incoming,premean=premean,raw=raw,noise=noise,
         rho=rho,targetcoeff=targetcoeff,constant=constant,sourcecf=sourcecf,lfc=lfc,l6=l6)
print("finite",all(np.isfinite(v).all() for v in ans.values()))
