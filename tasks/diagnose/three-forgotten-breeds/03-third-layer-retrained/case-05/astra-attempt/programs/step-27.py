# WHY: Compare all 560 triplets using only parameter-derived gradient templates and conv3 affine-weight summaries, including an Adam-style coordinate scaling.
import numpy as np
from scipy.special import expit
from itertools import combinations
w=np.load('/work/weights.npz'); sets=np.array(list(combinations(range(16),3)))
F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
D=w['conv3_w'].sum((2,3)); b=w['conv3_b']
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
all_scores=[]; conf=[]
for t in [0,.5,1,2]:
 for beta in [0,.5,1]:
  for res in [.25,.5,1]:
   p=F.copy()
   for mat,bi in [(w['fc1_w'],w['fc1_b']),(S6,w['conv6_b']),(S5,w['conv5_b']),
                  (np.eye(96)+res*S4,w['conv4_b'])]:
    p=p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)+beta*bi/(bi.std()+1e-9))
    p=p@mat
   p=p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9))
   p=p-p.mean(0)
   for adam in [0,.5,1]:
    scale=(np.sqrt(np.mean(p*p,axis=0))+1e-7)**adam
    G=p[sets].sum(1)/scale
    for mu in [.2,.3,.4]:
     q=b+mu*D.sum(1)
     # Cosine comparison of an observed parameter summary against a predicted update direction.
     score=-(G@q)/(np.linalg.norm(G,axis=1)*np.linalg.norm(q)+1e-12)
     all_scores.append(score); conf.append((t,beta,res,adam,mu))
all_scores=np.array(all_scores); conf=np.array(conf)
# Each convention contributes equally to the rank-based summary.
ranks=np.argsort(np.argsort(-all_scores,axis=1),axis=1)+1
meanrank=ranks.mean(0)
print('Triplets with lowest mean weight-only rank:')
for i in np.argsort(meanrank)[:20]:
 print(sets[i].tolist(),'mean rank',round(float(meanrank[i]),1),'top10 fraction',round(float((ranks[:,i]<=10).mean()),3))
freq=np.zeros(16)
for row in ranks:
 for k in np.flatnonzero(row<=10): freq[sets[k]]+=1
print('Membership frequencies in top-10 triplets:',np.round(freq/(len(ranks)*10),3))
sel=np.all(np.isclose(conf,np.array([.5,.5,.5,.5,.3])),axis=1)
score=all_scores[sel][0]
print('Middle convention:')
for i in np.argsort(-score)[:15]: print(sets[i].tolist(),round(float(score[i]),4))
np.savez('/work/triplet_weight_scores.npz',sets=sets,scores=all_scores,params=conf,ranks=ranks)
