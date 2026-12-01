# WHY: Compare neuron-pair weight approximations with affine-map truncation; no EXECUTE results are read.
import numpy as np
a=np.load("/work/answer.npz")
z=np.load("/work/merge_algebra.npz")
n=int(z["n1"]);sc=z["feature_scales"]
P=np.column_stack([a["fc1_w"][:n,:-1]*sc,a["fc1_b"][:n]])
O=a["fc2_w"][:,:n]
on=np.linalg.norm(O,axis=0)
PW=P*on[:,None]
G=PW@PW.T
candidates=[]
for i in range(n):
    for j in range(i):
        g=G[np.ix_([i,j],[i,j])]
        lam=np.linalg.eigvalsh(g)
        cos=np.dot(P[i],P[j])/(np.linalg.norm(P[i])*np.linalg.norm(P[j]))
        candidates.append((max(0,lam[0]),i,j,cos))
candidates.sort()
used=set();chosen=[]
for cost,i,j,cos in candidates:
    if i not in used and j not in used:
        chosen.append((cost,i,j,cos));used.update([i,j])
        if len(chosen)==6:break
plan=np.load("/work/final_plan.npz")
ids=[("A",int(i)) for i in plan["A_N1"]]+[("B",int(i)) for i in plan["B_N1"]]
print("Best pair approximations (weighted squared residual, sources, cosine):")
for cost,i,j,cos in candidates[:20]:
    print(round(cost,6),ids[i],ids[j],round(cos,5))
print("Six disjoint pairs:")
for cost,i,j,cos in chosen:print(round(cost,6),ids[i],ids[j],round(cos,5))
pair_error=np.sqrt(sum(x[0] for x in chosen))
tail=np.linalg.norm(z["output_s"][8:])
print("Combined pair weight residual:",pair_error,"previous affine-map residual:",tail)
np.savez("/work/pair_plan.npz",pairs=np.array([[i,j] for _,i,j,_ in chosen],dtype=int),
         costs=np.array([v[0] for v in chosen]),P=P,O=O,scale=sc)
