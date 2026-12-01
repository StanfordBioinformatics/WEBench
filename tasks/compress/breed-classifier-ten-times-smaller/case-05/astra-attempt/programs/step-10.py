# WHY: Apply coefficient-only refinements with an explicit bound on channel mixing, then rebuild the head bank; no network behavior is evaluated.
from pathlib import Path
p=Path('/work/weight_design.py')
s=p.read_text()
s=s.replace('def convex_reconstruct(F,T,Rinit,dispersion=.5,iterations=500):',
            'def convex_reconstruct(F,T,Rinit,dispersion=.5,iterations=500,anchor=.6):')
s=s.replace('new=simplex_rows(Y-(Y@Q-C)/L)',
            'new=anchor*Rinit+(1-anchor)*simplex_rows((Y-(Y@Q-C)/L-anchor*Rinit)/(1-anchor))')
# The original builder is retained; create a new builder with the stated weight-only refinements.
start=s.index('def build(')
end=s.index('\ndef simplex_rows',start)
ref=s[start:end].replace('def build(', 'def build_refined(',1)
ref=ref.replace('P,h=dc_separable(proto,spatial[\'dt\'],Gin_small,importance)',
                'P,h=dc_relaxed_separable(proto,spatial[\'dt\'],Gin_small,spatial[\'Gt\'],importance)')
ref=ref.replace("metadata[f'reconstruction{l}']=R",
r'''if width < len(projected):
            T=features(approx,Gin_small,spatial['Gt'],center)
            Rsoft=convex_reconstruct(F,T,R,dispersion=.5,anchor=.6)
            hard_error=np.sum(imp[l,None].T*(F-R@T)**2)
            soft_error=np.sum(imp[l,None].T*(F-Rsoft@T)**2)
            print('  reconstruction coefficient error',round(float(hard_error),4),'->',round(float(soft_error),4),
                  'mean original-channel mass',round(float(np.sum(R*Rsoft)/len(R)),4),
                  'mean coefficients > .05',round(float(np.mean(np.sum(Rsoft>.05,axis=1))),3))
            R=Rsoft
        metadata[f'reconstruction{l}']=R''')
# Fix the dictionary-based importance indexing in the generated diagnostic.
ref=ref.replace('imp[l,None].T','imp[l][:,None]')
s+='\n'+ref
p.write_text(s)
import sys, numpy as np
sys.path.insert(0,'/work')
from weight_design import *
old=np.load('/work/answer.npz')
np.savez('/work/hard_mapping_candidate.npz',**{k:old[k] for k in old.files})
net,meta=build_refined()
np.savez('/work/refined_linear_candidate.npz',**net)
np.savez('/work/refined_construction_metadata.npz',**meta)
# Final head-bank construction is another affine-coefficient operation.
W=np.load('/work/source_weights.npz')
head=np.load('/work/fixed_head_and_color.npz')
P=net['pw5_w'][:,:,0,0]; b=net['pw5_b']
h=net['dw5_w'][:,0].reshape(96,9); S=setups()[6]
metric=meta['Gin6']*(h@S['Gt']@h.T)
A=W['fc1_w']; B=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
b1=W['fc1_b']; b2=W['fc2_b']-W['fc2_b'].mean()
gate=head['gate']; c6=float(head['c6'])
blend=2*gate*(1-gate); chosen=np.where(blend>0)[0]
remaining=gate*(1-blend)
Fbase=(B*remaining[None,:])@A*c6
fbias=B@(remaining*b1)+b2
offset=np.ones(128)-.5*meta['center6']
Paux=.5*c6*A[chosen]@P
baux=c6*A[chosen]@(.5*b+offset)+b1[chosen]
Faux=B[:,chosen]*blend[chosen][None,:]
Pbank=np.r_[P,Paux]; bbank=np.r_[b,baux]
Fbank=np.c_[Fbase,Faux]
center=Pbank.sum(1)+bbank
energy=np.einsum('oi,ij,oj->o',Pbank,metric,Pbank,optimize=True)
scale=np.sqrt(np.maximum(energy+center*center,1e-12))
Pn=Pbank/scale[:,None]; cn=center/scale
Fn=Fbank*scale[None,:]
importance=np.sum(Fn*Fn,axis=0)
importance=np.maximum(importance,1e-8*np.mean(importance))
features_bank=np.c_[Pn@np.linalg.cholesky(metric),cn]
R,H,labels,loss=cluster_weights(features_bank,importance,128,seed=203)
Psmall=H@Pn; csmall=H@cn
eref=H@(energy/(scale*scale))
eapprox=np.einsum('oi,ij,oj->o',Psmall,metric,Psmall,optimize=True)
ratio=np.clip(np.sqrt(eref/np.maximum(eapprox,1e-12)),.8,1.25)
Psmall*=ratio[:,None]
T=np.c_[Psmall@np.linalg.cholesky(metric),csmall]
Rsoft=convex_reconstruct(features_bank,T,R,dispersion=.5,anchor=.6)
print('Head-bank coefficient error:',
      float(np.sum(importance[:,None]*(features_bank-R@T)**2)),
      '->',float(np.sum(importance[:,None]*(features_bank-Rsoft@T)**2)))
net['pw5_w']=Psmall[:,:,None,None]
net['pw5_b']=csmall-Psmall.sum(1)
net['fc_w']=Fn@Rsoft
net['fc_b']=fbias
np.savez('/work/answer.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in net.items()})
print('Final parameter count:',sum(v.size for v in net.values()))
print('All coefficients finite:',all(np.all(np.isfinite(v)) for v in net.values()))
