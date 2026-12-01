# WHY: Rank all breed triples by weight-only alignment with conv5's folded-normalization discrepancy, including padding geometry.
import numpy as np, itertools, collections
w=np.load("/work/weights.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]
q7=1-np.abs(np.arange(7)-3)/8
C=(w["conv6_w"][:,:,:,0]*q7).sum(2)
S=(w["conv5_w"][:,:,0,:]*q7).sum(2)
b=w["conv5_b"]
triples=np.array(list(itertools.combinations(range(16),3)))
pos=lambda x:np.maximum(x,0)
templates={}
for fmode in [0,1]:
 for hmode in [0,1]:
  D=(F if fmode==0 else pos(F))@(H if hmode==0 else pos(H))
  for g6 in [0,1]:
   E=D if g6==0 else pos(D)
   T=E@C
   for g5 in [0,1]:
    V=T if g5==0 else pos(T)
    V=V-V.mean(0)
    V=V-V.mean(1,keepdims=True)
    V=V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-12)
    templates[f"{fmode}{hmode}{g6}{g5}"]=V
votes=collections.Counter(); ranks=[]; allrows=[]
target=np.flatnonzero(np.all(triples==[9,14,15],axis=1))[0]
for mu in [.45,.55,.65,.75,.85]:
 r=b+mu*S.sum(1); r=r-r.mean()
 local=collections.Counter()
 for key,T in templates.items():
  V=T[triples].sum(1)
  sc=-(V@r)/(np.linalg.norm(V,axis=1)*np.linalg.norm(r))
  ix=np.argsort(-sc)
  best=tuple(triples[ix[0]])
  votes[best]+=1; local[best]+=1
  rank=int(np.where(ix==target)[0][0]+1)
  ranks.append(rank)
  allrows.append((mu,key,best,rank,sc[target],sc[ix[0]]))
 print("mu",mu,"best-set votes",local.most_common())
print("TOTAL",votes.most_common(15))
print("Target rank min/median/max",min(ranks),np.median(ranks),max(ranks))
for mu,key,best,rank,st,sbest in allrows:
 if key in ["0000","0011","1011","1111"]:
  print(mu,key,"best",best,"rank(9,14,15)",rank,"alignment",round(st,3),"best alignment",round(sbest,3))
np.savez("/work/padding_templates.npz",**templates)
np.savez("/work/padding_analysis.npz",S5=S,C6=C,q7=q7,triples=triples)
