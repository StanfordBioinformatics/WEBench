# WHY: Check whether conv3's classwise affine-weight suppression is also present in unchanged conv5 and conv6.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
w=np.load('/work/weights.npz'); F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
scores={l:[] for l in [3,5,6]}
for t in [0,.5,1,2]:
 for beta in [0,.5,1]:
  def gate(p,b):
   return p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)+beta*b/(b.std()+1e-9))
  p6=gate(gate(F,w['fc1_b'])@w['fc1_w'],w['conv6_b'])
  p5=gate(p6@S6,w['conv5_b'])
  p3=gate(p5@S5,w['conv4_b'])@(np.eye(96)+.5*S4)
  p3*=expit(t*p3/(np.sqrt(np.mean(p3*p3,axis=1,keepdims=True))+1e-9))
  for l,p in [(3,p3),(5,p5),(6,p6)]:
   p/=np.linalg.norm(p,axis=1,keepdims=True)+1e-9
   p-=p.mean(0)
   S=w[f'conv{l}_w'].sum((2,3))
   for mu in {3:[.2,.3,.4],5:[.4,.7,1],6:[.2,.3,.4]}[l]:
    q=w[f'conv{l}_b']+mu*S.sum(1)
    s=p@q
    scores[l].append((s-s.mean())/(s.std()+1e-9))
for l in [3,5,6]:
 a=np.array(scores[l])
 print('Layer',l,'average standardized affine projections')
 print(np.round(a.mean(0),3))
 print('Mean ranks',np.round(np.array([rankdata(s) for s in a]).mean(0),2))
means={l:np.array(v).mean(0) for l,v in scores.items()}
print('Conv3 minus mean control score',np.round(means[3]-(means[5]+means[6])/2,3))
print('Conv3 minus conv5 score',np.round(means[3]-means[5],3))
np.savez('/work/affine_control_diagnostics.npz',**{f'layer_{l}':np.array(a) for l,a in scores.items()})
