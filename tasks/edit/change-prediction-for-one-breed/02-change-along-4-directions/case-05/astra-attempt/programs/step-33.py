# WHY: Summarize recorded tests and inspect the submission without evaluating a network.
import numpy as np, hashlib
m=np.load("/work/measurements.npz")
new=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"]
                    for i in (25,26,27)])
p0=m["z"].argmax(axis=1)
p1=new.argmax(axis=1)
eligible=(p0[:4]==2)
report={
    "target_output3":int(np.sum(p1[:4]==3)),
    "target_total":4,
    "eligible_target_success":int(np.sum(p1[:4][eligible]==3)),
    "eligible_target_total":int(eligible.sum()),
    "close_retained":int(np.sum(p1[4:12]==p0[4:12])),
    "close_total":8,
    "unrelated_retained":int(np.sum(p1[12:]==p0[12:])),
    "unrelated_total":24,
}
print(report)
print("Changed example indices:",np.flatnonzero(p0!=p1).tolist())
a=np.load("/work/answer.npz")
assert set(a.files)=={"U","V"}
assert a["U"].shape==(128,4) and a["V"].shape==(4,129)
assert a["U"].dtype==np.float64 and a["V"].dtype==np.float64
assert all(np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e6 for k in a.files)
print("Edit matrix rank:",np.linalg.matrix_rank(a["U"]@a["V"]))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/native_audit.npz",source_predictions=p0,edited_predictions=p1)
print("No hidden photographs were tested; hidden-gate success is unknown.")
