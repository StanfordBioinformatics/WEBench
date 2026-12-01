# WHY: Compare output-weight distributions and their alignment with head weight statistics;
# all calculations use weights only and do not compute network activations.
import numpy as np
V=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
print("Output-weight quantiles [0,.1,.25,.5,.75,.9,1]")
for j in range(12):
    print(j, np.round(np.quantile(V[j],[0,.1,.25,.5,.75,.9,1]),4))
print("Output weight cosine similarities:")
print(np.round((V@V.T)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(V,axis=1)[None,:]),3))
summaries={
    "fc1_row_mean":A.mean(axis=1),
    "fc1_row_norm":np.linalg.norm(A,axis=1),
    "fc1_bias":a,
    "fc2_col_norm":np.linalg.norm(V,axis=0),
}
for name,s in summaries.items():
    print(name,"range",np.round(np.quantile(s,[0,.25,.5,.75,1]),4))
    ix=np.argsort(s)
    for bucket in [ix[:32],ix[32:64],ix[64:96],ix[96:]]:
        print("  quartile means", np.round(V[:,bucket].mean(axis=1),4))
print("Positive/negative masses and top-weight counts")
for j in range(12):
    print(j, "pos",round(np.maximum(V[j],0).sum(),4),
          "neg",round(np.minimum(V[j],0).sum(),4),
          "column wins",int((V.argmax(axis=0)==j).sum()),
          "top 16 mean",round(np.sort(V[j])[-16:].mean(),4))
for G in groups:
    print("GROUP",G)
    for j in G:
        print(j,"wins within group",int((np.array(G)[V[G].argmax(axis=0)]==j).sum()))
print("Weight-product V@A row mean / norm and bias contraction V@a")
P=V@A
for j in range(12):
    print(j, round(P[j].mean(),5),round(np.linalg.norm(P[j]),5),round((V@a)[j],5))
