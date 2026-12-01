# WHY: Add a fixed weight-derived blend of folded-head and head-oriented features, then compress its affine coefficient bank by weight-only clustering.
import numpy as np, sys
from pathlib import Path
sys.path.insert(0,'/work')
from weight_design import setups, cluster_weights
W=np.load('/work/source_weights.npz')
Z=np.load('/work/answer.npz')
net={k:np.array(Z[k]) for k in Z.files}
np.savez('/work/linear_head_candidate.npz',**net)
meta=np.load('/work/construction_metadata.npz')
head=np.load('/work/fixed_head_and_color.npz')
P=net['pw5_w'][:,:,0,0]
b=net['pw5_b']
h=net['dw5_w'][:,0].reshape(96,9)
S=setups()[6]
Gc=meta['Gin6']
# This is a Gram matrix of filter coefficients, not an activation covariance measurement.
metric=Gc*(h@S['Gt']@h.T)
A=W['fc1_w']; B=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
b1=W['fc1_b']; b2=W['fc2_b']-W['fc2_b'].mean()
gate=head['gate']; c6=float(head['c6'])
blend=2*gate*(1-gate)
chosen=np.where(blend>0)[0]
remaining=gate*(1-blend)
Fbase=(B*remaining[None,:])@A*c6
fbias=B@(remaining*b1)+b2
# Fixed odd-part replacement for the inner rectifier, with a parameter-derived affine offset.
offset=np.ones(128)-.5*meta['center6']
Paux=.5*c6*A[chosen]@P
baux=c6*A[chosen]@(.5*b+offset)+b1[chosen]
Faux=B[:,chosen]*blend[chosen][None,:]
Pbank=np.concatenate([P,Paux],axis=0)
bbank=np.r_[b,baux]
Fbank=np.concatenate([Fbase,Faux],axis=1)
center=Pbank@np.ones(96)+bbank
energy=np.einsum('oi,ij,oj->o',Pbank,metric,Pbank,optimize=True)
scale=np.sqrt(np.maximum(energy+center*center,1e-12))
Pn=Pbank/scale[:,None]; bn=bbank/scale; cn=center/scale
Fn=Fbank*scale[None,:]
importance=np.sum(Fn*Fn,axis=0)
importance=np.maximum(importance,1e-8*np.mean(importance))
features=np.c_[Pn@np.linalg.cholesky(metric),cn]
R,H,labels,loss=cluster_weights(features,importance,128,seed=203)
Psmall=H@Pn
csmall=H@cn
eref=H@(energy/(scale*scale))
eapprox=np.einsum('oi,ij,oj->o',Psmall,metric,Psmall,optimize=True)
ratio=np.clip(np.sqrt(eref/np.maximum(eapprox,1e-12)),.8,1.25)
Psmall*=ratio[:,None]
bsmall=csmall-Psmall@np.ones(96)
net['pw5_w']=Psmall[:,:,None,None]
net['pw5_b']=bsmall
net['fc_w']=Fn@R
net['fc_b']=fbias
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in net.items()})
np.savez('/work/head_bank_metadata.npz',labels=labels,ratio=ratio,scale=scale,
         blend=blend,chosen=chosen,reconstruction=R,projection=H)
print('Head-oriented coefficient rows:',len(chosen))
print('Total affine feature-bank rows:',len(Pbank),'compressed to',len(Psmall))
print('Weighted coefficient-bank squared error:',loss)
print('Weighted coefficient-bank relative error:',loss/float(np.sum(importance*np.sum(features*features,axis=1))))
print('Norm-restoration percentiles:',np.round(np.percentile(ratio,[0,25,50,75,100]),4))
groups=[np.where(labels==j)[0] for j in range(128)]
print('Groups containing only original final-conv rows:',sum(np.all(g<128) for g in groups))
print('Groups containing only head-oriented rows:',sum(np.all(g>=128) for g in groups))
print('Mixed groups:',sum(np.any(g<128) and np.any(g>=128) for g in groups))
print('Final total numbers:',sum(v.size for v in net.values()))
print('Final arrays finite:',all(np.all(np.isfinite(v)) for v in net.values()))
