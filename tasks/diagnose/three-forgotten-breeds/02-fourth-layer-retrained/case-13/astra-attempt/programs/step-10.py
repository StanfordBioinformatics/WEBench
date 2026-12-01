# WHY: Compare weight-only forgetting/redistribution contrasts rather than assuming uniform redistribution.
import numpy as np
from itertools import combinations
w=np.load("/work/source_weights.npz")
C4=np.load("/work/padding_mats.npz")["C4"]
ds=np.load("/work/class_directions.npz")
sp=np.load("/work/spatial_directions.npz")
S=np.array(list(combinations(range(16),3)))
F=w["fc2_w"]-w["fc2_w"].mean(0)
def norm(a): return a/np.linalg.norm(a,axis=1,keepdims=True)
embeddings={"fc2":norm(F), "head":norm(F@w["fc1_w"]),
            "signed":ds["s0_d1"]}
np.set_printoptions(precision=3,suppress=True,linewidth=200)
print("fc2 cosine similarities")
print(np.round(embeddings["fc2"]@embeddings["fc2"].T,2))
cats=np.isin(np.arange(16),[0,2,4,9,11])
summary=np.zeros(len(S)); count=0
saved=[]
for dname,D in [("signed",ds["s0_d1"]),("spatial",sp["t1_spTrue_bdTrue"])]:
    for ename,E in embeddings.items():
        G=E@E.T
        for temp in [2,5,10]:
            for animal_prior in [0,2]:
                sim=temp*G+animal_prior*(cats[:,None]==cats[None,:])
                V=[]
                for ss in S:
                    retained=np.ones(16,bool);retained[ss]=False
                    a=np.exp(sim[ss][:,retained]-sim[ss][:,retained].max(1,keepdims=True))
                    a/=a.sum(1,keepdims=True)
                    V.append((D[ss]-a@D[retained]).sum(0))
                V=np.array(V)
                for power in [1,.5]:
                    A=np.sign(V)*np.abs(V)**power
                    A-=A.mean(1,keepdims=True); A/=np.linalg.norm(A,axis=1,keepdims=True)
                    scores=[]
                    for mu in [.6,.7,.8]:
                        q=w["conv4_b"]+mu*C4.sum(1);q-=q.mean()
                        scores.append(-(A@q))
                    score=np.mean(scores,axis=0)
                    # Rank aggregation gives each stated prior the same influence.
                    ranks=np.argsort(np.argsort(-score))
                    summary+=ranks;count+=1
                    saved.append(score)
                    if temp==5 and power==.5:
                        ix=np.argsort(-score)[:6]
                        print(dname,ename,"animal_prior",animal_prior,
                              [(tuple(S[i]),round(float(score[i]),3)) for i in ix])
print("Aggregate rank, redistribution models:")
for i in np.argsort(summary)[:25]:
    print(tuple(S[i]),round(float(summary[i]/count),2))
np.savez("/work/triple_geometry.npz",sets=S,scores=np.array(saved),rank_sum=summary)
