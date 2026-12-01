# WHY: Correct weight sums for finite feature-map boundaries and compare robust residual/class-weight alignments.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz')
p=np.array([5,6,7,8,7,6,5])/8
U=w['conv5_w'][:,:,0,:]; V=w['conv6_w'][:,:,:,0]
S5=U@p; S6=V@p
b=w['conv5_b']; s=S5.sum(1)
F=w['fc2_w']; F=F-F.mean(0); H=w['fc1_w']
print('Padding-corrected correlations')
for l,sz,dilation in [(2,16,1),(3,16,2),(4,8,1),(5,8,1),(6,8,1)]:
    K=w[f'conv{l}_w']; kh,kw=K.shape[-2:]
    ph=1-np.abs(np.arange(kh)-kh//2)*dilation/sz
    pw=1-np.abs(np.arange(kw)-kw//2)*dilation/sz
    ss=np.einsum('oihw,h,w->o',K,ph,pw)
    bb=w[f'conv{l}_b']
    fit=np.polyfit(ss,bb,1)
    print(l,'corr',round(np.corrcoef(ss,bb)[0,1],5),'fit',np.round(fit,4),
          'err',round(np.std(bb-np.polyval(fit,ss)),4))
print('Current residual range at scale .6:', np.quantile(b+.6*s,[0,.1,.25,.5,.75,.9,1]))
allsc={}
for fg,cg in [(0,0),(1,0),(0,1),(1,1)]:
    c=(np.maximum(F,0) if fg else F)@H
    d=(np.maximum(c,0) if cg else c)@S6
    for dg in [0,1]:
      dd=np.maximum(d,0) if dg else d
      dd=dd/(np.sqrt((dd*dd).mean(0))+0.1*np.sqrt((dd*dd).mean()))[None,:]
      dd-=dd.mean(0)
      dd/=np.linalg.norm(dd,axis=1,keepdims=True)
      for m in [.4,.6,.8]:
       r=b+m*s
       r-=np.median(r)
       for clip in [0,.5,1]:
        rr=clip*np.tanh(r/clip) if clip else r
        score=dd@rr
        key=f'{fg}{cg}{dg}_m{m}_clip{clip}'
        allsc[key]=score
        if m==.6:
            print(key,np.round(score,3),'lowest',np.argsort(score)[:6])
np.savez('/work/padding_stats.npz', S5=S5,S6=S6,**allsc)
