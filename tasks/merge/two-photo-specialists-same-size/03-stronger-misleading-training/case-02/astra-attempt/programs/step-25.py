# WHY: Construct a fixed-width merge using only weight-derived masks and exact copying/reindexing; no behavior-dependent fitting is performed.
import numpy as np, json
np.set_printoptions(precision=4,suppress=True,linewidth=180)
D=np.concatenate([(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for s in ["A","B"]])
_,_,vt=np.linalg.svd(D,full_matrices=False)
q=vt[0]
if q.sum()>0:q=-q
masks={}
report={}
for s in ["A","B"]:
    f=W[s+"_fc1_w"]
    df=f-W["base_fc1_w"]
    hkeep=np.sort(np.argsort(np.linalg.norm(df,axis=1))[-64:])
    dc=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    alignment=(dc@q)/np.linalg.norm(dc,axis=1)
    vals=np.sort(alignment)
    valid=np.where((vals[:-1]>=.55)&(vals[1:]<=.85))[0]
    gap=valid[np.argmax(vals[valid+1]-vals[valid])]
    threshold=(vals[gap]+vals[gap+1])/2
    eligible=np.flatnonzero(alignment<threshold)
    guards=np.flatnonzero(alignment<-.35)
    head=W[s+"_fc2_w"][:,hkeep]
    head=head-head.mean(0)
    _,ss,vh=np.linalg.svd(head,full_matrices=False)
    V=vh[:7]
    class_change=V.T@(V@df[hkeep])
    importance=np.linalg.norm(class_change,axis=0)
    others=np.setdiff1d(eligible,guards)
    chosen=others[np.argsort(importance[others])[-(64-len(guards)):]]
    ckeep=np.sort(np.r_[guards,chosen])
    assert len(ckeep)==len(hkeep)==64
    masks[s+"_conv6"]=ckeep
    masks[s+"_fc1"]=hkeep
    report[s]={"alignment_threshold":float(threshold),
               "suppressed_core":np.setdiff1d(np.arange(128),eligible).tolist(),
               "guards":guards.tolist(),"conv6_keep":ckeep.tolist(),"fc1_keep":hkeep.tolist(),
               "additional_removed":np.setdiff1d(eligible,ckeep).tolist()}
    print(s,"threshold",threshold,"core size",128-len(eligible),"guards",guards)
    print("kept conv6",ckeep)
    print("additional removed",report[s]["additional_removed"])

names=[f"conv{k}_{p}" for k in range(1,7) for p in ["w","b"]]+["attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
ans={name:np.array(W["base_"+name],dtype=np.float64,copy=True)
     for name in names if name not in ["fc2_w","fc2_b"]}
ans["conv6_w"]=np.concatenate([W[s+"_conv6_w"][masks[s+"_conv6"]] for s in ["A","B"]]).copy()
ans["conv6_b"]=np.concatenate([W[s+"_conv6_b"][masks[s+"_conv6"]] for s in ["A","B"]]).copy()
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).copy()
for t,s in enumerate(["A","B"]):
    ch=masks[s+"_conv6"]; hu=masks[s+"_fc1"]
    sl=slice(64*t,64*(t+1))
    ans["fc1_w"][sl,sl]=W[s+"_fc1_w"][np.ix_(hu,ch)]
    ans["fc1_b"][sl]=W[s+"_fc1_b"][hu]
    ans["fc2_w"][8*t:8*(t+1),sl]=W[s+"_fc2_w"][:,hu]
ans["attn_q"]=np.zeros(128,dtype=np.float64)
assert set(ans)==set(names)
np.savez("/work/answer.npz",**ans)
np.savez("/work/packed_weight_masks.npz",**masks,q=q)
with open("/work/packed_design.json","w") as f:json.dump(report,f,indent=2)
print("Wrote /work/answer.npz; all tensors float64; max magnitude",
      max(np.abs(a).max() for a in ans.values()))
