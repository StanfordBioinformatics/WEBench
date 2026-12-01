# WHY: Construct a fixed weight-only pruning-and-packing design; no fitting to EXECUTE results.
import numpy as np, json
answer={k[len("base_"):]:np.array(v,dtype=np.float64,copy=True)
        for k,v in W.items() if k.startswith("base_")}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
metadata={}
for group,p in enumerate(["A","B"]):
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    balance=np.linalg.norm(d1,axis=0)/np.linalg.norm(d6,axis=1)
    protected=np.flatnonzero(d6.sum(axis=1)>0)
    kept=list(protected)
    for j in np.argsort(-balance):
        if int(j) not in kept:
            kept.append(int(j))
        if len(kept)==64:
            break
    c=np.sort(np.array(kept,dtype=int))
    h=np.sort(np.argsort(np.linalg.norm(d1,axis=1))[-64:])
    cs=np.arange(group*64,(group+1)*64)
    hs=cs.copy()
    os=np.arange(group*8,(group+1)*8)
    answer["conv6_w"][cs]=W[p+"_conv6_w"][c]
    answer["conv6_b"][cs]=W[p+"_conv6_b"][c]
    answer["fc1_w"][np.ix_(hs,cs)]=W[p+"_fc1_w"][np.ix_(h,c)]
    answer["fc1_b"][hs]=W[p+"_fc1_b"][h]
    answer["fc2_w"][np.ix_(os,hs)]=W[p+"_fc2_w"][:,h]
    answer["fc2_b"][os]=W[p+"_fc2_b"]
    metadata[p]={"conv6":c.tolist(),"fc1":h.tolist(),"protected":protected.tolist()}
    print(p,metadata[p])
np.savez("/work/packed_balance.npz",**answer)
np.savez("/work/answer.npz",**answer)
with open("/work/packed_balance.json","w") as f:
    json.dump(metadata,f)
print("Saved fixed candidate; largest magnitude",max(np.max(np.abs(a)) for a in answer.values()))
