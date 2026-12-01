# WHY: Construct the merge from parameter-derived task units and an analytic common-sign ReLU folding identity.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
plan=np.load("/work/block_plan.npz")
info={}
eligible=[]
for s in ["A","B"]:
    c=W[s+"_conv6_w"].reshape(128,-1)
    f=W[s+"_fc1_w"]
    carriers=np.argsort(c.sum(1))[-3:]
    polarity=f[:,carriers].sum(1)
    df=f-W["base_fc1_w"]
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    drift=np.sqrt(np.sum(df*df,axis=1)+db*db)
    o=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(0)
    saliency=drift*np.linalg.norm(o,axis=0)
    ix=np.where(polarity>-.03)[0]
    info[s]=(polarity,saliency,carriers)
    eligible.extend((float(saliency[i]),s,int(i)) for i in ix)
assert len(eligible)>=112
chosen=sorted(eligible,reverse=True)[:112]
cores={s:np.array(sorted(i for _,ss,i in chosen if ss==s),dtype=int) for s in ["A","B"]}

out={k[5:]:np.array(v,dtype=np.float64,copy=True)
     for k,v in W.items() if k.startswith("base_")}
out["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
out["conv6_b"]=np.zeros(128,dtype=np.float64)
out["fc1_w"]=np.zeros((128,128),dtype=np.float64)
out["fc1_b"]=np.zeros(128,dtype=np.float64)
out["fc2_w"]=np.zeros((16,128),dtype=np.float64)
out["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
record={}
offset=0
for t,s in enumerate(["A","B"]):
    ci=plan[s+"_conv6"]
    hi=cores[s]
    other=np.setdiff1d(np.arange(128),hi)
    f=W[s+"_fc1_w"][:,ci]
    # Coefficient polarity is computed from weights, not observed activation values.
    folded=other[f[other].sum(1)>-.3]
    pruned=np.setdiff1d(other,folded)
    cs=slice(64*t,64*(t+1))
    os=slice(8*t,8*(t+1))
    hs=slice(offset,offset+len(hi))
    fs=slice(offset+len(hi),offset+len(hi)+8)
    out["conv6_w"][cs]=W[s+"_conv6_w"][ci]
    out["conv6_b"][cs]=W[s+"_conv6_b"][ci]
    out["fc1_w"][hs,cs]=f[hi]
    out["fc1_b"][hs]=W[s+"_fc1_b"][hi]
    out["fc2_w"][os,hs]=W[s+"_fc2_w"][:,hi]
    # Subtracting the minimum coefficient across classes changes only a common logit.
    original=W[s+"_fc2_w"][:,folded]
    positive=original-original.min(axis=0,keepdims=True)
    scales=positive.sum(axis=1)
    assert np.all(scales>0)
    out["fc1_w"][fs,cs]=(positive@f[folded])/scales[:,None]
    out["fc1_b"][fs]=(positive@W[s+"_fc1_b"][folded])/scales
    out["fc2_w"][os,fs]=np.diag(scales)
    record[s+"_conv6"]=ci
    record[s+"_core"]=hi
    record[s+"_folded"]=folded
    record[s+"_pruned"]=pruned
    record[s+"_fold_coefficients"]=positive
    record[s+"_fc1_offset"]=np.array(offset)
    print(s,"core",len(hi),hi)
    print(s,"folded",len(folded),folded)
    print(s,"pruned",len(pruned),pruned)
    print(s,"fc1 slots",offset,"through",offset+len(hi)+7,
          "fold scales",scales)
    offset+=len(hi)+8
assert offset==128
assert all(np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6 and a.dtype==np.float64
           for a in out.values())
np.savez("/work/fold_plan.npz",**record)
np.savez("/work/fold_merge.npz",**out)
np.savez("/work/answer.npz",**out)
print("Saved folded design to answer.npz; max magnitude",
      max(float(np.max(np.abs(a))) for a in out.values()))
