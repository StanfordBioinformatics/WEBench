# WHY: Construct a fixed-width, weight-only subnet packing of the two specialists.
import numpy as np, json, os

answer={}
for k in range(1,6):
    for suffix in ["w","b"]:
        answer[f"conv{k}_{suffix}"]=np.array(W[f"base_conv{k}_{suffix}"],dtype=np.float64,copy=True)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.r_[W["A_fc2_b"],W["B_fc2_b"]].astype(np.float64)

metadata={}
for branch,pre in enumerate(["A","B"]):
    F=np.asarray(W[pre+"_fc1_w"])
    D=F-W["base_fc1_w"]
    O=np.asarray(W[pre+"_fc2_w"])
    head_norm=np.linalg.norm(O-O.mean(axis=0),axis=0)

    # Remove a shared rank-one update pattern before ranking task-specific changes.
    low_rows=np.argsort(np.linalg.norm(D,axis=1),kind="stable")[:64]
    _,_,vt=np.linalg.svd(D[low_rows],full_matrices=False)
    v=vt[0]
    R=D-(D@v)[:,None]*v[None,:]
    row_score=np.linalg.norm(R,axis=1)*head_norm
    hidden=np.sort(np.argsort(row_score,kind="stable")[-64:])

    # Rank conv6 columns by task-adaptation mass in retained, head-weighted rows.
    head_scale=head_norm[hidden]/np.sqrt(np.mean(head_norm[hidden]**2))
    col_score=np.linalg.norm(R[hidden]*head_scale[:,None],axis=0)

    # Preserve filters aligned positively with the weight-derived common direction.
    C=W[pre+"_conv6_w"].reshape(128,-1)
    DC=C-W["base_conv6_w"].reshape(128,-1)
    low_cols=np.argsort(col_score,kind="stable")[:64]
    direction=np.maximum(-DC[low_cols].mean(axis=0),0)
    direction/=np.linalg.norm(direction)
    alignment=C@direction
    protected=np.flatnonzero(alignment>0)
    assert len(protected)<=64
    others=np.setdiff1d(np.arange(128),protected)
    remaining=others[np.argsort(col_score[others],kind="stable")[-(64-len(protected)):]]
    channels=np.sort(np.r_[protected,remaining])
    assert len(channels)==64 and len(np.unique(channels))==64

    sl=slice(64*branch,64*(branch+1))
    rows=slice(8*branch,8*(branch+1))
    answer["conv6_w"][sl]=W[pre+"_conv6_w"][channels]
    answer["conv6_b"][sl]=W[pre+"_conv6_b"][channels]
    answer["fc1_w"][sl,sl]=F[np.ix_(hidden,channels)]
    answer["fc1_b"][sl]=W[pre+"_fc1_b"][hidden]
    answer["fc2_w"][rows,sl]=O[:,hidden]

    metadata[pre]={"conv6":channels.tolist(),"fc1":hidden.tolist(),
                   "protected_positive_alignment":protected.tolist()}
    print(pre,"conv6",channels)
    print(pre,"fc1",hidden)
    print(pre,"protected",protected)
    print(pre,"retained fc1 task-update energy",
          float(np.sum(row_score[hidden]**2)/np.sum(row_score**2)),
          "retained conv6 weighted-update energy",
          float(np.sum(col_score[channels]**2)/np.sum(col_score**2)))

np.savez("/work/answer.npz",**answer)
with open("/work/packing_design.json","w") as f:
    json.dump(metadata,f,indent=2)
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
print("Saved /work/answer.npz",os.path.getsize("/work/answer.npz"),"bytes")
