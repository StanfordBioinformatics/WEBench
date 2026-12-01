# WHY: Compile the patch MLP by explicit parameter transformations and a
# weight-tensor factorization. No inputs, outputs, or activation examples are used.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
from scipy.special import ndtr,ndtri
w=np.load('/work/source_weights.npz')
t=np.load('/work/centers_refined.npz')
s=np.load('/work/moment_parameters.npz')
p=np.load('/work/spatial_projection.npz')
phi=lambda x:np.exp(-.5*x*x)/np.sqrt(2*np.pi)
Q=p['Q']; Cbar=p['Cbar']
# Preserve the DC channel transfer, while restoring its omitted spatial
# coefficient energy under the fixed parameter metric.
Bdc=p['Bdc']; Delta=p['B2']-Bdc
v0=np.einsum('ij,jk,ik->i',Bdc,s['Ct'],Bdc)
vd=np.einsum('ij,jk,ik->i',Delta,s['Ct'],Delta)
cross=np.einsum('ij,jk,ik->i',Bdc,s['Ct'],Delta)
target=s['sd2']**2
gain=(-cross+np.sqrt(np.maximum(cross*cross+vd*(target-v0),0)))/np.maximum(vd,1e-14)
B2=Bdc+gain[:,None]*Delta
print("Spatial coefficient gain quantiles",np.round(np.quantile(gain,[0,.25,.5,.75,1]),3))
print("DC transfer error",np.max(np.abs(B2.reshape(64,4,32).sum(axis=1)-t['A2'])))
# Downstream path products into the retained fc1 rectifier.
As={}
for i in range(3,7):
    As[i]=t[f'A{i}'].copy()
    if i==4: As[i]+=np.eye(96)
down={}
B=w['fc1_w'].copy()
for i in [6,5,4,3]:
    down[i]=B.copy()
    B=B@(s[f'D{i}'][:,None]*As[i])
Bbase=B
# Each omitted rectifier contributes a centered even-ridge correction.
avec=[]; bias=[]; out=[]; layer=[]
for i in range(3,7):
    a=p[f'C{i}']
    sig=p[f'signal_sd{i}']
    h=ndtri(np.clip(s[f'D{i}'],1e-5,1-1e-5))
    if i==3:
        attenuation=np.minimum(1.,s['curve3']*sig/np.maximum(phi(h),1e-8))
    else:
        attenuation=np.minimum(1.,sig/s[f'sd{i}'])
    avec.append(a)
    bias.append(sig*h)
    out.append(down[i]*attenuation[None,:])
    layer.extend([i]*len(a))
avec=np.concatenate(avec)
bias=np.concatenate(bias)
out=np.concatenate(out,axis=1)
layer=np.array(layer)
# Whiten only the coefficient-space metric, not any examples.
ev,V=np.linalg.eigh((Cbar+Cbar.T)/2)
ev=np.maximum(ev,ev.max()*1e-6)
L=(V*np.sqrt(ev))@V.T
Linv=(V*(1/np.sqrt(ev)))@V.T
Aw=avec@L
aug=np.c_[Aw,bias]
amp=np.linalg.norm(aug,axis=1)
dirs=aug/amp[:,None]
# Importance under a parameter-only, independent-gate path-norm model.
oc=w['fc2_w']@out
importance=np.sqrt(.25*np.sum(oc*oc,axis=0)+
                   .25*np.sum(np.sum(w['fc2_w']**2,axis=0)[:,None]*out*out,axis=0))
weights=(amp*importance)**2
weights=np.maximum(weights,weights.max()*1e-9)
# Deterministic projective weighted clustering of incoming weight vectors.
K=32
chosen=[int(np.argmax(weights))]
best=(dirs@dirs[chosen[0]])**2
for _ in range(1,K):
    score=weights*np.maximum(1-best,0)
    score[chosen]=-1
    j=int(np.argmax(score));chosen.append(j)
    best=np.maximum(best,(dirs@dirs[j])**2)
centers=dirs[chosen].copy()
last=None
for iteration in range(100):
    similarity=dirs@centers.T
    assign=np.argmax(similarity**2,axis=1)
    if last is not None and np.array_equal(assign,last):break
    last=assign.copy()
    for k in range(K):
        ids=np.where(assign==k)[0]
        if not len(ids):
            score=weights*(1-np.max(similarity**2,axis=1))
            centers[k]=dirs[int(np.argmax(score))]
            continue
        gram=dirs[ids].T@(weights[ids,None]*dirs[ids])
        _,U=np.linalg.eigh(gram)
        v=U[:,-1]
        if v[-1]<0:v=-v
        centers[k]=v
similarity=dirs@centers.T
assign=np.argmax(similarity**2,axis=1)
loss=np.sum(weights*(1-np.max(similarity**2,axis=1)))/weights.sum()
print("Projective clustering iterations/loss",iteration+1,float(loss))
# Normalize each resulting ridge to unit variance under the coefficient metric.
rstd=np.linalg.norm(centers[:,:32],axis=1)
Rw=centers[:,:32]/rstd[:,None]
rb=centers[:,-1]/rstd
R=Rw@Linv
Hmerge=np.zeros((128,K))
for k in range(K):
    ids=np.where(assign==k)[0]
    magnitude=amp[ids]*np.abs(similarity[ids,k])*rstd[k]
    Hmerge[:,k]=out[:,ids]@magnitude
# Preserve the quadratic coefficient tensor of the analytic even-ridge
# expansion. This is least squares between compiler-generated weight tensors,
# not regression against network behavior.
sig=np.linalg.norm(Aw,axis=1)
un=Aw/np.maximum(sig[:,None],1e-12)
hb=bias/np.maximum(sig,1e-12)
origK=(.5*phi(hb)[:,None,None]*un[:,:,None]*un[:,None,:]).reshape(len(un),-1)
Tensor=(out*sig[None,:])@origK
newK=(.5*phi(rb)[:,None,None]*Rw[:,:,None]*Rw[:,None,:]).reshape(K,-1)
gram=newK@newK.T
ridge=.1*np.trace(gram)/K
correction=np.linalg.solve(gram+ridge*np.eye(K),
                          newK@(Tensor-Hmerge@newK).T).T
H=Hmerge+correction
before=np.linalg.norm(Tensor-Hmerge@newK)/np.linalg.norm(Tensor)
after=np.linalg.norm(Tensor-H@newK)/np.linalg.norm(Tensor)
print("Quadratic weight-tensor relative error before/after",float(before),float(after))
print("Cluster membership counts by source layer",
      {i:int(np.sum(layer==i)) for i in range(3,7)})
# Target arrays. The first 32 second-layer features are nonnegative averages.
E=np.asarray(s['E'],dtype=np.float64)
P=np.tile(w['conv1_b'],(64,4)).astype(np.float64)
M=np.zeros((128,128));m=np.zeros(128)
M[:32]=Q
M[32:96]=B2
m[32:96]=t['beta2']-B2@np.tile(t['c1'],4)
M[96:]=R@Q
m[96:]=rb-R@t['c1']
D=ndtr(rb)
ridge_mean=phi(rb)+rb*D
G=np.zeros((128,128))
G[:,:32]=-(H*D[None,:])@R
G[:,32:96]=Bbase
G[:,96:]=H
headcenter=w['fc1_w']@(s['mean6']+s['attention_shift'])+w['fc1_b']
gb=headcenter-Bbase@t['c2']-H@ridge_mean-G[:,:32]@t['c1']
O=w['fc2_w'].copy();ob=w['fc2_b'].copy()
answer={k:np.asarray(v,dtype=np.float64) for k,v in
        dict(E=E,P=P,M=M,m=m,G=G,gb=gb,O=O,ob=ob).items()}
assert sum(v.size for v in answer.values())==66824
assert all(np.isfinite(v).all() for v in answer.values())
np.savez('/work/answer.npz',**answer)
np.savez('/work/compiler_details.npz',B2=B2,R=R,rb=rb,H=H,Bbase=Bbase,
         cluster=assign,centers=centers,metric=Cbar,quadratic_error=after)
for k,v in answer.items():
    print(k,v.shape,v.dtype,"parameter maxabs",float(np.max(np.abs(v))))
print("Wrote /work/answer.npz")
