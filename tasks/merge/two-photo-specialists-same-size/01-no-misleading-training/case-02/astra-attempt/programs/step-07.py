# WHY: Build the fixed-width merge using only weight-change scores, with no behavioral fitting.
import numpy as np, json
names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
out={k:np.array(W["base_"+k],dtype=np.float64,copy=True) for k in names}
out["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
out["conv6_b"]=np.zeros(128,dtype=np.float64)
out["attn_q"]=np.zeros(128,dtype=np.float64)
out["fc1_w"]=np.zeros((128,128),dtype=np.float64)
out["fc1_b"]=np.zeros(128,dtype=np.float64)
out["fc2_w"]=np.zeros((16,128),dtype=np.float64)
out["fc2_b"]=np.zeros(16,dtype=np.float64)
manifest={}
for t,p in enumerate(["A","B"]):
    d=np.asarray(W[p+"_fc1_w"])-np.asarray(W["base_fc1_w"])
    cs=np.linalg.norm(d,axis=0)
    hs=np.linalg.norm(d,axis=1)
    c=np.sort(np.argsort(-cs,kind="stable")[:64])
    h=np.sort(np.argsort(-hs,kind="stable")[:64])
    sl=slice(64*t,64*(t+1))
    ol=slice(8*t,8*(t+1))
    out["conv6_w"][sl]=W[p+"_conv6_w"][c]
    out["conv6_b"][sl]=W[p+"_conv6_b"][c]
    out["fc1_w"][sl,sl]=W[p+"_fc1_w"][np.ix_(h,c)]
    out["fc1_b"][sl]=W[p+"_fc1_b"][h]
    out["fc2_w"][ol,sl]=W[p+"_fc2_w"][:,h]
    out["fc2_b"][ol]=W[p+"_fc2_b"]
    manifest[p]={"conv6":c.tolist(),"fc1":h.tolist()}
    print(p,"conv6 selected",c.tolist())
    print(p,"fc1 selected",h.tolist())
    print("retained fc1 change energy, columns/rows",
          float(np.sum(cs[c]**2)/np.sum(cs**2)),
          float(np.sum(hs[h]**2)/np.sum(hs**2)))
np.savez("/work/answer.npz",**out)
with open("/work/merge_manifest.json","w") as f:
    json.dump(manifest,f,indent=2)
print("Saved /work/answer.npz")
print("max magnitude",max(float(np.max(np.abs(x))) for x in out.values()))
