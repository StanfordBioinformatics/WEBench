# WHY: Correct the validation script's tensor-count mistake and record final diagnostics; weights stay unchanged.
import numpy as np,json,hashlib
expected={
"conv1_w":(32,3,3,5),"conv1_b":(32,),
"conv2_w":(64,32,5,3),"conv2_b":(64,),
"conv3_w":(96,64,3,3),"conv3_b":(96,),
"conv4_w":(96,24,3,3),"conv4_b":(96,),
"conv5_w":(128,96,1,7),"conv5_b":(128,),
"conv6_w":(128,128,7,1),"conv6_b":(128,),
"attn_q":(128,),"fc1_w":(128,128),"fc1_b":(128,),
"fc2_w":(16,128),"fc2_b":(16,)}
answer=np.load("/work/answer.npz")
assert set(answer.files)==set(expected)
for k,shape in expected.items():
    assert answer[k].shape==shape
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all()
    assert np.max(np.abs(answer[k]))<=1e6
for i in range(1,6):
    for suffix in ["w","b"]:
        k=f"conv{i}_{suffix}"
        assert np.array_equal(answer[k],W["base_"+k])
assert np.array_equal(answer["attn_q"],W["base_attn_q"])
meta=json.load(open("/work/bound_exact_packed.json"))
report={"design":meta,"diagnostic_passes":[1,2,3,6,7],"diagnostics":{}}
rr=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
cc=[np.load(f"/work/pass_{i}.npz") for i in [6,7]]
y=np.concatenate([r["answer__outputs"] for r in cc])
g=np.concatenate([r["answer__pooled"] for r in cc])
for gi,p in enumerate(["A","B"]):
    yr=np.concatenate([r[p+"__outputs"] for r in rr])
    gr=np.concatenate([r[p+"__pooled"] for r in rr])
    yc=y[:,gi*8:(gi+1)*8]
    diff=(yc-yc.mean(1,keepdims=True))-(yr-yr.mean(1,keepdims=True))
    private_err=max(float(np.max(np.abs(g[:,slot]-gr[:,e[1]])))
                    for slot,e in enumerate(meta["mapping"]) if e[0]==p)
    report["diagnostics"][p]={
        "agreement":int(np.sum(yc.argmax(1)==yr.argmax(1))),"samples":24,
        "centered_logit_RMS_difference":float(np.sqrt(np.mean(diff**2))),
        "private_channel_max_difference":private_err}
report["sha256"]=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
report["limitation"]="Only synthetic probes were tested; hidden photograph accuracy is unknown."
json.dump(report,open("/work/final_report.json","w"))
print("Validated all",len(expected),"tensors.")
print("Largest magnitude",max(float(np.max(np.abs(answer[k]))) for k in answer.files))
print("Final design:",len(meta["A_pruned"]),"A channels pruned;",
      len(meta["B_pruned"]),"B channels pruned;",len(meta["shared"]),"shared channels.")
print("SHA256",report["sha256"])
