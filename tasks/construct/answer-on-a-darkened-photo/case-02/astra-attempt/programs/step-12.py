# WHY: Improve the head by decomposing class-readout coefficient tensors into 48 fixed thresholded directions.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
from scipy.linalg import solve
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
B=np.load("/work/bottleneck.npz")
HD=np.load("/work/head_design.npz")
k6=conv_operator(Z["conv6_w"])
attention=HD["attention"]
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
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
    sc=B["scale5"][:,pos].reshape(-1)
    cc*=sc[:,None]*sc[None,:]
    cv=mc@cc@mc.T
    diag=np.diag(cv).reshape(128,8)
    localvar[:,pos]=diag
safe=np.maximum(np.sqrt(np.maximum(localvar,1e-9)),rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe[:,p])**(n+1)
noise=HD["noise"]
knots=np.array([-2.,-1.,0.,1.,2.])
directions=np.repeat(np.arange(128),len(knots))
shifts=(noise[:,None]*knots[None,:]).reshape(-1)
cb=betapool[directions]+shifts
cs=rawsig[directions]
ccf=coeff(cb,cs)
cg=tensor_gram(ccf,ccf,rho[np.ix_(directions,directions)])
cross=tensor_gram(sourcecf,ccf,rho[:,directions])
head=HD["head"]; classcross=head@cross
reg=.001*np.mean(np.diag(cg))
work=cg+reg*np.eye(len(cg)); rem=classcross.copy()
used=np.zeros(len(cg),bool); selected=[]
for _ in range(48):
    diag=np.maximum(np.diag(work),1e-15)
    score=np.sum(rem*rem,axis=0)/diag
    score[used]=-np.inf
    j=int(np.argmax(score)); used[j]=True; selected.append(j)
    col=work[:,j].copy(); rv=rem[:,j].copy()
    rem-=rv[:,None]*col[None,:]/diag[j]
    work-=col[:,None]*col[None,:]/diag[j]
selected=np.array(selected)
readout=solve(cg[np.ix_(selected,selected)]+reg*np.eye(48),
              classcross[:,selected].T,assume_a="pos").T
means=moments(cb,cs)[0]
f1w=l6[directions[selected]]
f1b=cb[selected]-f1w@B["m4"]
f2b=HD["headb"]+head@HD["mean6"]-readout@means[selected]
gs=tensor_gram(sourcecf,sourcecf,rho)
targetgram=head@gs@head.T
errorgram=targetgram-2*readout@classcross[:,selected].T+readout@cg[np.ix_(selected,selected)]@readout.T
print("class coefficient residual",float(np.trace(errorgram)/np.trace(targetgram)))
print("chosen direction/threshold pairs",
      [(int(directions[j]),float(knots[j%5])) for j in selected])
old=np.load("/work/answer.npz")
ans={k:old[k].copy() for k in old.files}
ans.update(f1_w=f1w,f1_b=f1b,f2_w=readout,f2_b=f2b)
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in ans.items()})
np.savez("/work/final_head_structure.npz",directions=directions[selected],
         knots=knots[selected%5],noise=noise,coefficient_residual=np.trace(errorgram)/np.trace(targetgram))
print("all tensors finite",all(np.isfinite(v).all() for v in ans.values()))
