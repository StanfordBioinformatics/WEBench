# WHY: Summarize returned test outputs and verify artifact integrity, without evaluating or modifying the network.
import numpy as np, hashlib, json
m=np.load("/work/measured.npz")
ps=[np.load(f"/work/pass_{i}.npz") for i in range(46,51)]
L0=np.concatenate([p["source__outputs"] for p in ps])
L1=np.concatenate([p["answer__outputs"] for p in ps])
p0=L0.argmax(1); p1=L1.argmax(1)
eligible=(m["breeds"]==8)&(p0==2)
report={
    "robust_target_eligible_success":[int(np.sum(p1[eligible]==3)),int(eligible.sum())],
    "robust_all_targets_destination":[int(np.sum(p1[:4]==3)),4],
    "robust_close_retention":[int(np.sum(p1[4:12]==p0[4:12])),8],
    "robust_unrelated_retention":[int(np.sum(p1[12:]==p0[12:])),24],
    "robust_non_target_max_logit_difference":float(np.max(np.abs(L1[4:]-L0[4:]))),
    "source_original_receiver_activation_max":float(np.max(m["H"][:,66])),
}
a=np.load("/work/answer.npz")
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,4) and a["V"].shape==(4,129)
assert a["U"].dtype==np.float64 and a["V"].dtype==np.float64
assert all(np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6 for k in a.files)
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha=="9ca7330c727f9b327732227363ff21cef27f8e83d166fa575dd028d93b8c4fd3"
report["sha256"]=sha
json.dump(report,open("/work/test_report.json","w"),indent=2)
print(report)
