# WHY: Rank dog head pathways by weight-only overlap with cat pathways and inspect outliers.
import numpy as np
Z=np.load("/work/source_weights.npz")
F=Z["fc1_w"]; b=Z["fc1_b"]; d=Z["fc2_w"][1]-Z["fc2_w"][0]
Q=F/np.linalg.norm(F,axis=1,keepdims=True)
pos=np.where(d>0.15)[0]; neg=np.where(d<-.15)[0]
P=np.maximum(F,0)
cat=-(d[d<0]@P[d<0]); dog=d[d>0]@P[d>0]
specific=cat/(cat+dog+1e-12)
catraw=-(d[d<0]@F[d<0]); dograw=d[d>0]@F[d>0]
print("dog rows: d, top cat cosine, cat neighbour, cat-overlap, global-path alignment, sumweights")
for i in sorted(pos, key=lambda i: -(P[i]@specific/P[i].sum())):
    sim=Q[neg]@Q[i]; nn=neg[np.argmax(sim)]
    align=(F[i]@(d@F))/(np.linalg.norm(F[i])*np.linalg.norm(d@F))
    print(int(i),round(d[i],3),round(sim.max(),3),int(nn),
          round(P[i]@specific/P[i].sum(),3),round(align,3),round(F[i].sum(),3))
print("feature strongest species specificity, cat then dog")
print(sorted(enumerate(specific),key=lambda t:t[1],reverse=True)[:24])
print(sorted(enumerate(specific),key=lambda t:t[1])[:24])
for i in [16,18,23,58,63,95,106,118,127]:
    print("ROW",i,"neg",list(zip(np.argsort(F[i])[:12].tolist(),np.round(np.sort(F[i])[:12],3))),
          "pos",list(zip(np.argsort(F[i])[-12:][::-1].tolist(),np.round(np.sort(F[i])[-12:][::-1],3))))
print("catweightedrow",np.round(catraw,3))
print("dogweightedrow",np.round(dograw,3))
np.savez("/work/head_geometry.npz",Q=Q,cat=cat,dog=dog,specific=specific)
