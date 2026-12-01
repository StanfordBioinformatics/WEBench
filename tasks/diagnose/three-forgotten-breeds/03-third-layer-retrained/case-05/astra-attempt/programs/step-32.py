# WHY: Compare weight-only low-frequency inhibitory energy with spatial-detail energy in conv3 and unchanged control layers.
import numpy as np
from scipy.special import expit
w=np.load('/work/weights.npz'); F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
stats={k:[] for k in [3,5,6]}
for t in [0,.5,1,2]:
 for beta in [0,.5]:
  def gate(p,b):
   return p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)+beta*b/(b.std()+1e-9))
  p6=gate(gate(F,w['fc1_b'])@w['fc1_w'],w['conv6_b'])
  p5=gate(p6@S6,w['conv5_b'])
  p3=gate(p5@S5,w['conv4_b'])@(np.eye(96)+.5*S4)
  p3*=expit(t*p3/(np.sqrt(np.mean(p3*p3,axis=1,keepdims=True))+1e-9))
  for l,p in [(3,p3),(5,p5),(6,p6)]:
   p=p-p.mean(0); C=w[f'conv{l}_w']; o,ic,kh,kw=C.shape
   mean=C.mean((2,3)); detail=C-mean[:,:,None,None]
   pdetail=p@detail.reshape(o,-1)
   E=np.sum(pdetail*pdetail,1)/(kh*kw-1)
   for mu in {3:[.25,.4],5:[.4,.6],6:[.2,.4]}[l]:
    q=mean+w[f'conv{l}_b'][:,None]/(ic*kh*kw*mu)
    pd=p@q
    stats[l].append(np.sum(np.minimum(pd,0)**2,1)/(E+1e-12))
for l in [3,5,6]:
 a=np.array(stats[l])
 print('Layer',l,'mean negative-DC/detail ratio',np.round(a.mean(0),3))
 print('rank (high first)',np.argsort(-a.mean(0)).tolist())
a={l:np.array(v).mean(0) for l,v in stats.items()}
print('Conv3 vs conv5 ratio',np.round(a[3]/a[5],3))
print('Conv3 vs conv6 ratio',np.round(a[3]/a[6],3))
np.savez('/work/spectral_weight_diagnostics.npz',**{f'layer_{k}':np.array(v) for k,v in stats.items()})
