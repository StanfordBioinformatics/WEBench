# WHY: Compare saved EXECUTE outputs only, and verify the frozen submission; no network is evaluated here.
import numpy as np, json, hashlib
src=np.load("/work/all_measurements.npz")
original=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (25,26,27)])
flipped=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in (28,29,30)])
reports={}
for name,p1log,p0log in [
    ("original",original,src["L"][:36]),
    ("horizontal_flip",flipped,src["L"][180:216])
]:
    p0=p0log.argmax(1); p1=p1log.argmax(1)
    eligible=np.arange(4)[p0[:4]==3]
    report={
        "target_success":int(np.sum(p1[eligible]==1)),
        "target_eligible":len(eligible),
        "close_retained":int(np.sum(p0[4:12]==p1[4:12])),
        "close_total":8,
        "unrelated_retained":int(np.sum(p0[12:]==p1[12:])),
        "unrelated_total":24,
        "changed_indices":np.flatnonzero(p0!=p1).tolist(),
        "target_predictions_before":p0[:4].tolist(),
        "target_predictions_after":p1[:4].tolist(),
        "max_nontarget_logit_change":float(np.abs(p1log[4:]-p0log[4:]).max())
    }
    reports[name]=report
    print(name,json.dumps(report,indent=2))
design=json.load(open("/work/design.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==design["sha256"]
print("Candidate unchanged:",digest)
a=np.load("/work/answer.npz")
print("Keys:",a.files,"; shapes:",a["U"].shape,a["V"].shape,
      "; dtypes:",a["U"].dtype,a["V"].dtype)
with open("/work/audit.json","w") as f: json.dump(reports,f,indent=2)
