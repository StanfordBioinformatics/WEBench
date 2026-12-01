# WHY: Inspect the compressed weights and derive a weight-only spatial-pooling metric from filter autocorrelations.
import numpy as np
from scipy.special import ndtr
d=np.load("/work/tensor_basis.npz")
run=int(np.load("/work/free_selection.npz")["best"])
z=np.load(f"/work/freefactor_{run}.npz")
R=d["R"];S=z["S"];B=z["B"]
coef=np.linalg.solve(R.T,S.T).T
print("source-combination L1 norms",np.round(np.abs(coef).sum(axis=1),3))
print("negative coefficient mass fractions",np.round(np.maximum(-coef,0).sum(axis=1)/np.abs(coef).sum(axis=1),3))
for name,C in [("raw",d["Craw"]),("combined",d["C"])]:
    print(name,"candidate standard-deviation proxies",np.round(np.sqrt(np.diag(coef@C@coef.T)),3))
K=np.load("/work/folded.npz")["K"].reshape(128,128,7)
P=d["P5"]
rv=.5**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
P12=np.linalg.eigh(P)
Proot=(P12[1]*np.sqrt(np.maximum(P12[0],0))[None,:])@P12[1].T
rvroot=np.linalg.cholesky(rv)
# L holds padded convolution coefficient maps, not activations.
L=np.zeros((8,128,128,8))
for outrow in range(8):
    for tap in range(7):
        inrow=outrow+tap-3
        if 0<=inrow<8: L[outrow,:,:,inrow]=K[:,:,tap]
L=np.einsum("picr,cd,rs->pids",L,Proot,rvroot,optimize=True).reshape(8,128,-1)
Dcov=np.einsum("pid,qid->ipq",L,L,optimize=True)
diag=np.diagonal(Dcov,axis1=1,axis2=2)
corr=Dcov/np.sqrt(diag[:,:,None]*diag[:,None,:])
print("vertical pre6 weight autocorrelation by separation",
      [round(float(np.mean(np.diagonal(corr,offset=h,axis1=1,axis2=2))),4) for h in range(8)])
# Horizontal correlation proxy from conv5's overlapping horizontal filter coefficients.
K5=np.asarray(W["conv5_w"]).reshape(128,96,7)
g5=np.asarray(W["bn5_gamma"]);t5=np.asarray(W["bn5_beta"])/g5
p5=ndtr(t5);ph5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=ph5+t5*p5;var5=(1+t5*t5)*p5+t5*ph5-m5*m5
cs=[p5,ph5/np.sqrt(2),-t5*ph5/np.sqrt(6),(t5*t5-1)*ph5/np.sqrt(24)]
den=np.sum(K5*K5,axis=(1,2))
rho_h=[1.]
for h in range(1,8):
    if h>=7:r=np.zeros(128)
    else:r=np.sum(K5[:,:,:7-h]*K5[:,:,h:],axis=(1,2))/den
    c=sum(cs[m-1]**2*r**m for m in range(1,5))/var5
    rho_h.append(float(np.mean(c)))
print("horizontal weight autocorrelation proxy",np.round(rho_h,4))
hc=np.array(rho_h)[np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])]
importance=np.linalg.norm(d["A"],axis=0)**2
alpha=[]
for m in range(1,25):
    vm=np.average(np.mean(corr**m,axis=(1,2)),weights=importance)
    hm=np.mean(hc**m)
    alpha.append(vm*hm)
alpha=np.array(alpha);alpha/=alpha[0]
# Retain a local-tensor component rather than relying entirely on the spatial prior.
weights=.25+.75*alpha
print("relative pooled tensor weights",np.round(alpha[:12],5))
print("conservative blended weights",np.round(weights[:12],5))
np.savez("/work/pooling_metric.npz",alpha=alpha,weights=weights,vertical_corr=corr,horizontal_corr=hc)
