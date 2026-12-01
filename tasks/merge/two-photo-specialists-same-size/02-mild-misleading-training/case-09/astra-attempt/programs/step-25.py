# WHY: Construct a fixed-width merged network from weight-derived subnetworks and analytic neuron aggregation.
import numpy as np, json
from pathlib import Path
groups=np.load("/work/fc1_groups.npz")
sub=np.load("/work/subspace_diagnostics.npz")
base_names=[k[len("base_"):] for k in W if k.startswith("base_")]
answer={name:np.array(W["base_"+name],dtype=np.float64,copy=True) for name in base_names}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.concatenate([W["A_fc2_b"],W["B_fc2_b"]]).astype(np.float64)
manifest={}
for pi,p in enumerate(["A","B"]):
    active=np.asarray(groups[p+"_fc1_high"],dtype=int)
    weak=np.asarray(groups[p+"_fc1_low"],dtype=int)
    d6=(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    d1=W[p+"_fc1_w"]-W["base_fc1_w"]
    positive=np.linalg.norm(np.maximum(d6,0),axis=1)
    downstream=np.linalg.norm(d1[active],axis=0)
    # Positive incoming adaptation is the principal signal; downstream support is a softer tie-breaker.
    score=positive*np.sqrt(downstream+1e-30)
    channels=np.sort(np.argsort(score)[-64:])
    unit_groups=[[int(i)] for i in active]
    if p=="A":
        # Three nearly unchanged weak rows form a separate inherited group.
        nearly_unchanged=weak[np.linalg.norm(d1[weak],axis=1)<.15]
        other=np.setdiff1d(weak,nearly_unchanged)
        unit_groups += [other.tolist(),nearly_unchanged.tolist()]
    else:
        unit_groups += [weak.tolist()]
    assert len(unit_groups)==64 and all(len(g)>0 for g in unit_groups)
    assert sorted(sum(unit_groups,[]))==list(range(128))
    cs=slice(64*pi,64*(pi+1))
    os=slice(8*pi,8*(pi+1))
    answer["conv6_w"][cs]=W[p+"_conv6_w"][channels]
    answer["conv6_b"][cs]=W[p+"_conv6_b"][channels]
    for j,ids in enumerate(unit_groups):
        row=64*pi+j
        answer["fc1_w"][row,cs]=W[p+"_fc1_w"][ids][:,channels].mean(axis=0)
        answer["fc1_b"][row]=W[p+"_fc1_b"][ids].mean()
        answer["fc2_w"][os,row]=W[p+"_fc2_w"][:,ids].sum(axis=1)
    # An independently indexed reference implements exactly the same pruning/aggregation.
    ref={name:np.array(W["base_"+name],dtype=np.float64,copy=True) for name in base_names}
    ref["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
    ref["conv6_b"]=np.zeros(128,dtype=np.float64)
    ref["conv6_w"][channels]=W[p+"_conv6_w"][channels]
    ref["conv6_b"][channels]=W[p+"_conv6_b"][channels]
    ref["attn_q"]=np.zeros(128,dtype=np.float64)
    ref["fc1_w"]=np.zeros((128,128),dtype=np.float64)
    ref["fc1_b"]=np.zeros(128,dtype=np.float64)
    ref["fc2_w"]=np.zeros((16,128),dtype=np.float64)
    ref["fc2_b"]=np.zeros(16,dtype=np.float64)
    ref["fc2_b"][os]=W[p+"_fc2_b"]
    for j,ids in enumerate(unit_groups):
        ref["fc1_w"][j,channels]=W[p+"_fc1_w"][ids][:,channels].mean(axis=0)
        ref["fc1_b"][j]=W[p+"_fc1_b"][ids].mean()
        ref["fc2_w"][os,j]=W[p+"_fc2_w"][:,ids].sum(axis=1)
    np.savez("/work/reference_"+p+".npz",**ref)
    manifest[p]={"conv6_channels":channels.tolist(),"fc1_groups":unit_groups,
                 "conv6_selection_scores":score.tolist()}
    print(p,"conv6 retained",channels)
    print(p,"conv6 score boundary",np.sort(score)[59:69])
    print(p,"fc1 group sizes",[len(g) for g in unit_groups])
    unweighted=set(np.argsort(positive)[-64:].tolist())
    print(p,"changes from positive-only selection: add",sorted(set(channels)-unweighted),
          "remove",sorted(unweighted-set(channels)))
np.savez("/work/answer.npz",**answer)
Path("/work/design.json").write_text(json.dumps(manifest,indent=2))
print("Saved answer, tensors",len(answer),
      "largest magnitude",max(float(np.max(np.abs(v))) for v in answer.values()))
print("All finite float64",all(v.dtype==np.float64 and np.isfinite(v).all() for v in answer.values()))
