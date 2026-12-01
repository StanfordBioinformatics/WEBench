# WHY: Form local, globally pooled, and centered Gram matrices of convolution
# coefficient operators. These are weight products, not network activations.
import numpy as np, time
t=time.time()
z=np.load("/work/source_weights.npz")
d=np.load("/work/schur_candidate_design.npz")
mu=np.load("/work/channel_directions.npz")["m6"]
W6=z["conv6_w"].reshape(128,128,7)
C5=d["C5"]
M=W6.transpose(0,2,1).reshape(128*7,128)
T=(M@C5@M.T).reshape(128,7,128,7).transpose(0,2,1,3)
Tf=T.reshape(128*128,49)

yy,xx=np.mgrid[:8,:8]
y,x=yy.ravel(),xx.ravel()
off=np.arange(-3,4)
ys=y[:,None]+off[None,:]
valid=(ys>=0)&(ys<8)
K=np.empty((49,64,64))
for a in range(7):
    for b in range(7):
        dy=ys[:,a,None]-ys[None,:,b]
        dx=x[:,None]-x[None,:]
        r2=dy*dy+dx*dx
        cov=.08*(r2==0)+.92*(.35*np.exp(-r2/(2*1.25**2))+
                             .65*np.exp(-np.sqrt(r2)/2.5))
        K[a*7+b]=cov*valid[:,a,None]*valid[None,:,b]
diagT=T[np.arange(128),np.arange(128)].reshape(128,49)
variance=diagT@K[:,np.arange(64),np.arange(64)]
sd=np.sqrt(np.maximum(variance,1e-15))
scale=mu/np.sqrt(np.mean(variance,axis=1))
local1=np.zeros((128,128));local2=local1.copy()
pool1=local1.copy();pool2=local1.copy()
for p in range(64):
    G=(Tf@K[:,p,:]).reshape(128,128,64)
    G2=G*G/(sd[:,p,None,None]*sd[None,:,:])
    local1+=G[:,:,p]/64
    local2+=G2[:,:,p]/64
    pool1+=G.sum(2)/(64*64)
    pool2+=G2.sum(2)/(64*64)
sc=scale[:,None]*scale[None,:]
local=.9*(.733*local1+.267*local2)*sc+.1*np.diag(mu*mu)
pooled=.9*(.733*pool1+.267*pool2)*sc+.1*np.diag(mu*mu)/64
within=(local-pooled)
within=(within+within.T)/2
q=z["attn_q"]
direction=2.141592653589793*within@q
temperature=float(2.141592653589793*q@within@q)
mix=1-np.exp(-max(temperature,0.))
head_metric=(1-mix)*pooled+mix*local
alpha=1+direction/mu
print("Pooled/local diagonal ratio quantiles:",
      np.round(np.quantile(np.diag(pooled)/np.diag(local),[0,.25,.5,.75,1]),4))
print("Centered Gram minimum eigenvalue:",float(np.linalg.eigvalsh(within).min()))
print("Attention coefficient temperature:",round(temperature,5),"head metric mixing:",round(mix,5))
print("Centered attention gain quantiles:",np.round(np.quantile(alpha,[0,.25,.5,.75,1]),4))
np.savez("/work/pooling_metrics.npz",local=local,pooled=pooled,within=within,
         head_metric=head_metric,attention_direction=direction,attention_gain=alpha)
print("Coefficient Gram seconds:",round(time.time()-t,2))
