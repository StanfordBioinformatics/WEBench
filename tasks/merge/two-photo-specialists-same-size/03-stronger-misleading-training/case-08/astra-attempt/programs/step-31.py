# WHY: Analyze final EXECUTE diagnostics and validate tensor integrity without modifying weights.
import numpy as np,json,hashlib
meta=json.load(open("/work/bound_exact_packed.json"))
ref=[np.load(f"/work/pass_{i}.npz") for i in [1,2,3]]
cand=[np.load(f"/work/pass_{i}.npz") for i in [6,7]]
g=np.concatenate([r["answer__pooled"] for r in cand])
h=np.concatenate([r["answer__fc1"] for r in cand])
y=np.concatenate([r["answer__outputs"] for r in cand])
report={"design":meta,"diagnostics":{}}
for gi,p in enumerate(["A","B"]):
    gr=np.concatenate([r[p+"__pooled"] for r in ref])
    hr=np.concatenate([r[p+"__fc1"] for r in ref])
    yr=np.concatenate([r[p+"__outputs"] for r in ref])
    yc=y[:,gi*8:(gi+1)*8]
    diff=(yc-yc.mean(1,keepdims=True))-(yr-yr.mean(1,keepdims=True))
    private=[(slot,entry[1]) for slot,entry in enumerate(meta["mapping"]) if entry[0]==p]
    private_err=max(np.max(np.abs(g[:,slot]-gr[:,j])) for slot,j in private)
    ids=np.array(meta[p+"_fc1"])
    he=h[:,gi*64:(gi+1)*64]-hr[:,ids]
    stats={"probe_prediction_agreement":int(np.sum(yc.argmax(1)==yr.argmax(1))),
           "probe_count":len(yc),
           "centered_logit_RMS_difference":float(np.sqrt(np.mean(diff**2))),
           "retained_fc1_RMS_difference":float(np.sqrt(np.mean(he**2))),
           "private_pooled_max_difference":float(private_err)}
    report["diagnostics"][p]=stats
    print(p,stats)
    print("per-batch prediction agreement",
          [int(np.sum(yc[i:i+8].argmax(1)==yr[i:i+8].argmax(1))) for i in [0,8,16]])
answer=np.load("/work/answer.npz")
assert len(answer.files)==19
for k in answer.files:
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all()
    assert np.abs(answer[k]).max()<=1e6
for i in range(1,6):
    for suffix in ["w","b"]:
        k=f"conv{i}_{suffix}"
        assert np.array_equal(answer[k],W["base_"+k])
assert np.array_equal(answer["attn_q"],W["base_attn_q"])
print("Shared trunk unchanged; finite float64 tensors; keys",answer.files)
report["sha256"]=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
json.dump(report,open("/work/final_report.json","w"))
print("SHA256",report["sha256"])
