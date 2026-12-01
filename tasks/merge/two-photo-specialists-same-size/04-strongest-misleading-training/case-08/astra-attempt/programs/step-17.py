# WHY: Write the stated weight-only packing design into the required architecture; no behavior is used to fit it.
import numpy as np
d=np.load("/work/packing_design.npz")
answer={name[len("base_"):]:np.array(value,dtype=np.float64,copy=True)
        for name,value in W.items() if name.startswith("base_")}
answer["conv6_w"]=np.concatenate([d["A_c6_w"],d["B_c6_w"]],axis=0)
answer["conv6_b"]=np.concatenate([d["A_c6_b"],d["B_c6_b"]])
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.concatenate([
    W[p+"_fc2_b"]-W[p+"_fc2_b"].mean() for p in ["A","B"]])
offset=0
manifest={}
for branch,p in enumerate(["A","B"]):
    f,fb,head=d[p+"_f1_w"],d[p+"_f1_b"],d[p+"_head"]
    low,high,labels=d[p+"_low"],d[p+"_high"],d[p+"_labels"]
    exact=list(high)
    if p==str(d["extra_source"]):
        exact.append(int(d["extra_unit"]))
    exact=np.array(sorted(exact),dtype=int)
    clusters=[low[(labels==j)&(~np.isin(low,exact))] for j in range(2)]
    incols=slice(64*branch,64*(branch+1))
    outrows=slice(8*branch,8*(branch+1))
    units=[]
    for i in exact:
        answer["fc1_w"][offset,incols]=f[i]
        answer["fc1_b"][offset]=fb[i]
        answer["fc2_w"][outrows,offset]=head[:,i]
        units.append(("exact",int(i),offset))
        offset+=1
    for group in clusters:
        importance=d[p+"_importance"][group]
        coeff=importance/importance.sum()
        answer["fc1_w"][offset,incols]=coeff@f[group]
        answer["fc1_b"][offset]=coeff@fb[group]
        answer["fc2_w"][outrows,offset]=head[:,group].sum(axis=1)
        units.append(("auxiliary",group.tolist(),offset))
        offset+=1
    manifest[p]=units
assert offset==128
for key,value in answer.items():
    answer[key]=np.asarray(value,dtype=np.float64)
    assert np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
np.savez("/work/answer.npz",**answer)
with open("/work/merge_manifest.txt","w") as f:
    f.write(repr(manifest))
print("Wrote /work/answer.npz")
print("conv6 channels:",answer["conv6_w"].shape[0],"fc1 units:",offset)
print("Branch fc1 counts:",{p:len(units) for p,units in manifest.items()})
print("Max weight magnitude:",max(float(np.max(np.abs(v))) for v in answer.values()))
print("All stem tensors unchanged:",all(np.array_equal(answer[k],W["base_"+k])
      for k in answer if k.startswith(("conv1","conv2","conv3","conv4","conv5"))))
