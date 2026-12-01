# WHY: Measure robustness of parameter-only suppression rankings across a fixed grid of weight-graph conventions.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
w=np.load('/work/weights.npz')
F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
D=w['conv3_w'].sum((2,3)); b=w['conv3_b']
n2=np.linalg.norm(w['conv2_w'].reshape(64,-1),axis=1)
profiles=np.stack([np.ones(64),n2/n2.mean(),np.maximum(w['conv2_b'],0)+.25])
profiles/=profiles.mean(1,keepdims=True)
scores=[]; params=[]
for t in [0,.25,.5,1,2]:
 for beta in [0,.5,1]:
  for res in [.25,.5,1]:
   p=F.copy()
   for mat,bi in [(w['fc1_w'],w['fc1_b']),(S6,w['conv6_b']),(S5,w['conv5_b']),
                   (np.eye(96)+res*S4,w['conv4_b'])]:
    pn=p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)
    bn=bi/(np.std(bi)+1e-9)
    p=p*expit(t*pn+beta*bn)
    p=p@mat
   # A graph weighting for conv3's output nodes, based only on the derived direction.
   p=p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9))
   p/=np.linalg.norm(p,axis=1,keepdims=True)+1e-9
   p-=p.mean(0)
   for mu in [.2,.3,.4]:
    for profile in profiles:
     q=b+mu*(D@profile)
     v=p@q
     scores.append((v-v.mean())/(v.std()+1e-9)); params.append((t,beta,res,mu))
scores=np.array(scores); params=np.array(params)
ranks=np.array([rankdata(v) for v in scores])
print('class: mean score, median score, mean rank (low = more suppressive), fraction in lowest three')
for j in range(16):
 print(j, np.round([scores[:,j].mean(),np.median(scores[:,j]),ranks[:,j].mean(),(ranks[:,j]<=3).mean()],3))
for t in [0,.25,.5,1,2]:
 sel=params[:,0]==t
 print('gate strength',t,'mean rank',np.round(ranks[sel].mean(0),2))
np.savez('/work/weight_robustness.npz',scores=scores,ranks=ranks,params=params)
