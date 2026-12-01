# WHY: Compare the same parameter-only suppression statistic in the altered layer and two unchanged control layers.
import numpy as np
from scipy.special import expit
from itertools import combinations
w=np.load('/work/weights.npz')
F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
sets=np.array(list(combinations(range(16),3)))
active=[np.flatnonzero([(m>>k)&1 for k in range(3)]) for m in range(1,8)]
single={k:[] for k in [3,5,6]}; triplets={k:[] for k in [3,5,6]}
for t in [0,.5,1,2]:
 for beta in [0,.5]:
  def gate(p,bi):
   return p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)+beta*bi/(bi.std()+1e-9))
  p=gate(F,w['fc1_b'])@w['fc1_w']
  p6=gate(p,w['conv6_b'])
  p5=gate(p6@S6,w['conv5_b'])
  p4=gate(p5@S5,w['conv4_b'])
  p3=p4@(np.eye(96)+.5*S4)
  p3=p3*expit(t*p3/(np.sqrt(np.mean(p3*p3,axis=1,keepdims=True))+1e-9))
  for layer,p in [(3,p3),(5,p5),(6,p6)]:
   p=p-p.mean(0)
   C=w[f'conv{layer}_w'].mean((2,3)); b=w[f'conv{layer}_b']
   fan=np.prod(w[f'conv{layer}_w'].shape[1:])
   mus={3:[.25,.4],5:[.4,.6],6:[.2,.4]}[layer]
   for adam in [0,1]:
    P=p/(np.sqrt(np.mean(p*p,axis=0))+1e-7)**adam
    P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-9)
    Hfull=P@P.T
    for mu in mus:
     R=C+b[:,None]/(fan*mu); Y=-P@R; energy=np.sum(R*R)
     single[layer].append(np.maximum(Y,0).__pow__(2).sum(1)/energy)
     vals=[]
     for ss in sets:
      H=Hfull[np.ix_(ss,ss)]; M=Y[ss]; best=np.zeros(C.shape[1])
      for a in active:
       X=np.linalg.solve(H[np.ix_(a,a)]+1e-9*np.eye(len(a)),M[a])
       gain=np.sum(X*M[a],axis=0); gain[np.any(X<0,axis=0)]=-np.inf
       best=np.maximum(best,gain)
      vals.append(best.sum()/energy)
     triplets[layer].append(vals)
for layer in [3,5,6]:
 a=np.array(single[layer])
 print('\nLayer',layer,'single-class explained fractions',np.round(a.mean(0),4))
 r=np.argsort(np.argsort(-np.array(triplets[layer]),axis=1),axis=1)+1
 freq=np.zeros(16)
 for row in r:
  for k in np.flatnonzero(row<=10): freq[sets[k]]+=1
 print('Top-10 triplet membership',np.round(freq/(len(r)*10),3))
 print('Top mean-rank triplets',[(sets[i].tolist(),round(float(r[:,i].mean()),1)) for i in np.argsort(r.mean(0))[:8]])
means={k:np.array(v).mean(0) for k,v in single.items()}
# Relative enrichment removes each layer's overall scale.
normed={k:v/v.mean() for k,v in means.items()}
print('\nConv3 single-factor enrichment over controls:',
      np.round(normed[3]-(normed[5]+normed[6])/2,3))
np.savez('/work/control_weight_diagnostics.npz',**{f'single_{k}':np.array(v) for k,v in single.items()},
         **{f'triplets_{k}':np.array(v) for k,v in triplets.items()},sets=sets)
