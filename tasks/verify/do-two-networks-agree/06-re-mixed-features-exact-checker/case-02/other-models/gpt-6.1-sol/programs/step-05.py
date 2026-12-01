# WHY: Analyze whole-box affine bounds and construct their maximizing corners from
# weight signs. These candidates are fixed from weights, not selected by network outputs.
import pickle, numpy as np
S=pickle.load(open("/work/state.pkl","rb"))
L=S["layers"][0]
stats=[]
for k,e in enumerate(L["definitions"]):
    radius=sum(abs(v) for v in e[:-1])
    ub=e[-1]+radius
    stats.append((k,e[-1],radius,ub,ub/radius))
print("First-layer relative upper-bound quantiles:",
      np.quantile([s[-1] for s in stats],[0,.1,.25,.5,.75,.9,1]))
rare=[s for s in stats if s[-1]<0.25]
print("Narrow-corner groups:",len(rare))
print("Their (group, bias, radius, upper, relative upper):",rare)
print("Other groups sample:",[s for s in stats if s[-1]>=0.25][:8])

# Rank candidate affine maximizers by a coefficient-only measure of downstream
# influence. This is an absolute-weight bound, not an output at the candidate.
Wa=dict(np.load("/work/weights.npz"))
influence=np.zeros(len(stats))
for n in "AB":
    lip=np.abs(Wa[n+"_W4"]) @ np.abs(Wa[n+"_W3"]) @ np.abs(Wa[n+"_W2"])
    for i in range(256):
        if S["kinds"][n][0,i]==2:
            k=int(S["groups"][n][0,i])
            influence[k]+=float(lip[0,i])*S["scales"][n][0,i]*stats[k][3]
order=sorted([s[0] for s in rare],key=lambda k:-influence[k])
order += sorted([s[0] for s in stats if s[0] not in order],key=lambda k:-influence[k])
corners=[]
for k in order:
    e=L["definitions"][k]
    corners.append([1.0 if v>=0 else -1.0 for v in e[:-1]])
np.save("/work/corner_candidates.npy",np.array(corners,dtype=np.float64))
np.save("/work/corner_groups.npy",np.array(order,dtype=np.int64))
print("First 8 candidate groups:",order[:8])
print("First 8 coefficient-bound scores:",influence[order[:8]])
print("First 8 candidate coordinates:",corners[:8])
