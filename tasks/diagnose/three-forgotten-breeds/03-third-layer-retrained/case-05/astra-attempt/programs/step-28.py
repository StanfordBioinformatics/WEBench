# WHY: Fit only supplied-weight tensors to a stated low-rank unlearning-update model; no examples, logits, activations, or EXECUTE results enter this calculation.
import numpy as np
from itertools import combinations
from scipy.special import expit
w=np.load('/work/weights.npz')
sets=np.array(list(combinations(range(16),3))); F=w['fc2_w']-w['fc2_w'].mean(0)
S4=np.zeros((96,96))
for g in range(4): S4[g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].sum((2,3))
S5=w['conv5_w'].sum((2,3)); S6=w['conv6_w'].sum((2,3))
C=w['conv3_w'].mean((2,3)); b=w['conv3_b']
active=[np.flatnonzero([(m>>k)&1 for k in range(3)]) for m in range(1,8)]
allsc=[]; configs=[]
for t in [0,.5,1,2]:
 for beta in [0,.5]:
  p=F.copy()
  for mat,bi in [(w['fc1_w'],w['fc1_b']),(S6,w['conv6_b']),(S5,w['conv5_b']),
                 (np.eye(96)+.5*S4,w['conv4_b'])]:
   p=p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9)+beta*bi/(bi.std()+1e-9))
   p=p@mat
  p=p*expit(t*p/(np.sqrt(np.mean(p*p,axis=1,keepdims=True))+1e-9))
  p=p-p.mean(0)
  for adam in [0,1]:
   P=p/(np.sqrt(np.mean(p*p,axis=0))+1e-7)**adam
   P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-9)
   Hfull=P@P.T
   for mu in [.25,.4]:
    # Original folded BN intercept suggests an old DC mean near -b/(fan_in*mu).
    R=C+b[:,None]/(576*mu)
    Y=-P@R
    vals=[]
    for ss in sets:
     H=Hfull[np.ix_(ss,ss)]; M=Y[ss]
     best=np.zeros(64)
     for a in active:
      X=np.linalg.solve(H[np.ix_(a,a)]+1e-9*np.eye(len(a)),M[a])
      gain=np.sum(X*M[a],axis=0)
      gain[np.any(X<0,axis=0)]=-np.inf
      best=np.maximum(best,gain)
     vals.append(best.sum()/np.sum(R*R))
    allsc.append(vals); configs.append((t,beta,adam,mu))
allsc=np.array(allsc)
ranks=np.argsort(np.argsort(-allsc,axis=1),axis=1)+1
meanrank=ranks.mean(0)
print('Best triplets by average rank in the nonnegative weight-factor model:')
for i in np.argsort(meanrank)[:20]:
 print(sets[i].tolist(),'mean rank',round(float(meanrank[i]),1),'mean explained fraction',round(float(allsc[:,i].mean()),4))
freq=np.zeros(16)
for row in ranks:
 for k in np.flatnonzero(row<=10): freq[sets[k]]+=1
print('Top-10 triplet membership fraction',np.round(freq/(len(ranks)*10),3))
np.savez('/work/weight_factor_scores.npz',sets=sets,scores=allsc,params=np.array(configs),ranks=ranks)
