# WHY: Finish the head by weight-operator composition and scalar analytic approximations, then write the required tensors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy import sparse
sys.path.insert(0,"/work")
from tensor_design import *
from conv_operator import conv_operator
E=np.load("/work/early_final.npz")
B=np.load("/work/bottleneck.npz")
k6=conv_operator(Z["conv6_w"])
beta6=(k6@B["m5"]+np.repeat(Z["conv6_b"],64)).reshape(128,64)
# Vertical convolution as a channel/row weight operator.
mc=np.zeros((128*8,128*8))
for dy in range(7):
    shift=np.zeros((8,8))
    for r in range(8):
        rr=r+dy-3
        if 0<=rr<8: shift[r,rr]=1
    mc+=np.kron(Z["conv6_w"][:,:,dy,0],shift)
localpre=np.zeros((64,128,128))
for col in range(8):
    positions=np.arange(8)*8+col
    sub=B["R5"][np.ix_(positions,positions)]
    cc=np.kron(B["C5channel"],sub)
    sc=B["scale5"][:,positions].reshape(-1)
    cc*=sc[:,None]*sc[None,:]
    cv=mc@cc@mc.T
    cv=cv.reshape(128,8,128,8)
    for row in range(8): localpre[row*8+col]=cv[:,row,:,row]
stdlocal=np.sqrt(np.maximum(np.diagonal(localpre,axis1=1,axis2=2).T,1e-9))
meanlocal,varlocal=moments(beta6,stdlocal)
localpost=np.empty_like(localpre)
for p in range(64):
    cf=coeff(beta6[:,p],stdlocal[:,p])
    localpost[p]=tensor_gram(cf,cf,
        localpre[p]/(stdlocal[:,p,None]*stdlocal[None,:,p]))
    ix=np.arange(128)
    localpost[p,ix,ix]+=np.maximum(varlocal[:,p]-np.diag(localpost[p]),0)
q=Z["attn_q"]
score=q@meanlocal+.5*np.einsum("i,pij,j->p",q,localpost,q)
attention=np.exp(score-score.max()); attention/=attention.sum()
pool=sparse.kron(sparse.eye(128),sparse.csr_matrix(attention[None,:]),format="csr")
poolconv=(pool@k6).toarray()
l6=poolconv@B["A5"]
betapool=beta6@attention
rawgram=l6@B["G44"]@l6.T
rawsig=np.sqrt(np.maximum(np.diag(rawgram),1e-10))
rho=np.clip(rawgram/(rawsig[:,None]*rawsig[None,:]),-1,1)
# Tensor coefficients of spatially smoothed rectifiers.
safe_local=np.maximum(stdlocal,rawsig[:,None]*1.00001)
sourcecf=np.zeros((ORDER,128))
for p in range(64):
    cf=coeff(beta6[:,p],safe_local[:,p])
    for n in range(ORDER):
        sourcecf[n]+=attention[p]*cf[n]*(rawsig/safe_local[:,p])**(n+1)
gsource=tensor_gram(sourcecf,sourcecf,rho)
mean6=meanlocal@attention
localcov=np.einsum("p,pij->ij",attention,localpost)
rescov=(localcov-gsource); rescov=(rescov+rescov.T)/2
ev,eu=np.linalg.eigh(rescov)
rescov=(eu*np.maximum(ev,0))@eu.T
tilt=rescov@q
mean6=np.maximum(mean6+tilt,1e-5)
# Analytic affine folding of fc1's rectifiers, using parameter-derived scales.
fc=Z["fc1_w"]; fcb=Z["fc1_b"]
mufc=fc@mean6+fcb
vfc=np.einsum("ij,jk,ik->i",fc,gsource,fc)
sfc=np.maximum(np.sqrt(np.maximum(vfc,0)),.3*np.linalg.norm(fc,axis=1))
gate=ndtr(mufc/sfc)
co=Z["fc2_w"]-Z["fc2_w"].mean(0)
head=co@(gate[:,None]*fc)
headb=co@(gate*fcb+sfc*phi(mufc/sfc))+Z["fc2_b"]-Z["fc2_b"].mean()
# Three fixed knots match the first two scalar smoothing moments.
noisevar=np.sum(attention[None,:]*(safe_local**2-rawsig[:,None]**2+
                  (beta6-betapool[:,None])**2),axis=1)
noise=np.sqrt(np.maximum(noisevar,0))
node=np.array([-np.sqrt(3),0,np.sqrt(3)])
nodeweight=np.array([1/6,2/3,1/6])
protocf=np.zeros((ORDER,128)); protomean=np.zeros(128)
for t,wt in zip(node,nodeweight):
    bb=betapool+t*noise
    protocf+=wt*coeff(bb,rawsig)
    protomean+=wt*moments(bb,rawsig)[0]
cross=tensor_gram(sourcecf,protocf,rho)
gp=tensor_gram(protocf,protocf,rho)
importance=np.sum(head*head,axis=0)
sel,a6=select_dictionary(cross,gp,importance,16,ridge=.001)
d6=mean6-a6@protomean[sel]
f1w=np.repeat(l6[sel],3,axis=0)
basebias=betapool[sel]-l6[sel]@B["m4"]
f1b=(basebias[:,None]+noise[sel,None]*node[None,:]).reshape(-1)
readout=head@a6
f2w=(readout[:,:,None]*nodeweight[None,None,:]).reshape(10,48)
f2b=headb+head@d6
err=np.diag(gsource)-2*np.sum(a6*cross[:,sel],axis=1)+np.einsum(
    "ij,jk,ik->i",a6,gp[np.ix_(sel,sel)],a6)
print("f1 pooled directions",sel.tolist())
print("head coefficient residual",float(np.dot(importance,np.maximum(err,0))/np.dot(importance,np.diag(gsource))))
print("attention prior min/max",attention.min(),attention.max())
print("query-tilt range",tilt.min(),tilt.max(),"score variance",float(q@rescov@q))
print("fc1 affine gates",np.quantile(gate,[0,.25,.5,.75,1]))
ans={k:E[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans.update(c4_w=B["c4_w"],c4_b=B["c4_b"],f1_w=f1w,f1_b=f1b,f2_w=f2w,f2_b=f2b)
# Darkening: g(x)=x+x^2/4-1 on photo inputs. The affine part is
# alpha*x+delta, obtained analytically from the weight-derived metric.
original=ans["c1_w"].copy()
ans["c1_w"]=original*IM["alpha"][None,:,None,None]
ans["c1_b"]=ans["c1_b"]+average_kernel(original.reshape(16,3,9),
    grid(range(-1,2),range(-1,2)),64,2)@IM["delta"]
ans={k:np.asarray(v,dtype=np.float64) for k,v in ans.items()}
np.savez("/work/answer.npz",**ans)
np.savez("/work/head_design.npz",directions=sel,A6=a6,d6=d6,attention=attention,
         tilt=tilt,head=head,headb=headb,gate=gate,noise=noise,rawsig=rawsig,
         mean6=mean6,G6=gsource)
print("submission parameter count",sum(v.size for v in ans.values()))
for k,v in ans.items():
    print(k,v.shape,"finite",np.isfinite(v).all(),"max magnitude",float(np.max(np.abs(v))))
