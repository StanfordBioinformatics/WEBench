# WHY: Build a fixed-width packed merge using only weight-derived saliency, without fitting to any EXECUTE result.
import numpy as np
import json

answer={}
for k in W:
    if k.startswith("base_"):
        answer[k[5:]]=np.array(W[k],dtype=np.float64,copy=True)
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
metadata={}
arrays={}

for group,p in enumerate(["A","B"]):
    f=np.asarray(W[p+"_fc1_w"])
    df=f-W["base_fc1_w"]
    db=W[p+"_fc1_b"]-W["base_fc1_b"]
    delta=np.column_stack([df,db])
    common=np.median(delta,axis=0)
    common/=np.linalg.norm(common)
    residual=delta-(delta@common)[:,None]*common[None,:]
    v=np.asarray(W[p+"_fc2_w"])
    vc=v-v.mean(axis=0,keepdims=True)
    head=np.linalg.norm(vc,axis=0)
    hidden_score=np.linalg.norm(residual,axis=1)*np.sqrt(head)
    hidx=np.sort(np.argsort(-hidden_score,kind="stable")[:64])
    channel_score=np.sqrt(np.sum(head[hidx,None]*df[hidx,:]**2,axis=0))
    cidx=np.sort(np.argsort(-channel_score,kind="stable")[:64])

    offset=group*64
    dst=np.arange(offset,offset+64)
    out=np.arange(group*8,group*8+8)
    answer["conv6_w"][dst]=W[p+"_conv6_w"][cidx]
    answer["conv6_b"][dst]=W[p+"_conv6_b"][cidx]
    answer["fc1_w"][np.ix_(dst,dst)]=f[np.ix_(hidx,cidx)]
    answer["fc1_b"][dst]=W[p+"_fc1_b"][hidx]
    answer["fc2_w"][np.ix_(out,dst)]=v[:,hidx]
    answer["fc2_b"][out]=W[p+"_fc2_b"]

    metadata[p]={"conv6_indices":cidx.tolist(),"fc1_indices":hidx.tolist(),
                 "hidden_score_cutoff":float(np.min(hidden_score[hidx])),
                 "channel_score_cutoff":float(np.min(channel_score[cidx]))}
    arrays[p+"_conv6_indices"]=cidx
    arrays[p+"_fc1_indices"]=hidx
    arrays[p+"_hidden_score"]=hidden_score
    arrays[p+"_channel_score"]=channel_score
    print(p,"conv6",cidx)
    print(p,"fc1",hidx)
    print(p,"hidden saliency energy retained",
          float(np.sum(hidden_score[hidx]**2)/np.sum(hidden_score**2)))
    print(p,"channel saliency energy retained",
          float(np.sum(channel_score[cidx]**2)/np.sum(channel_score**2)))

np.savez("/work/answer.npz",**answer)
np.savez("/work/packing_metadata.npz",**arrays)
with open("/work/packing_design.json","w") as f:
    json.dump(metadata,f,indent=2)
print("Saved /work/answer.npz",len(answer),"tensors",
      "max magnitude",max(float(np.max(np.abs(v))) for v in answer.values()))
