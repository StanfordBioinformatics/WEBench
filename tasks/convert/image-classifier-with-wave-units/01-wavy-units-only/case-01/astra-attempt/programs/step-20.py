# WHY: practice_summary — summarize saved EXECUTE results only; do not run or fit a network.
import numpy as np
import json, hashlib
from scipy.stats import norm

teachers, students = [], []
for p in range(1,17):
    r = np.load(f"/work/pass_{p}.npz")
    if p == 1:
        print("Saved result keys:", r.files)
    teachers.append(r["source__outputs"])
    students.append(r["answer__outputs"])
teacher = np.concatenate(teachers)
student = np.concatenate(students)
assert teacher.shape == student.shape == (128,2)
err = student-teacher
agree = np.argmax(teacher,axis=1) == np.argmax(student,axis=1)
n, k = len(agree), int(agree.sum())
z = norm.ppf(.975)
p = k/n
wilson_lower = (p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
metrics = {
    "samples": n,
    "class_agreements": k,
    "agreement": p,
    "relative_logit_rmse_L2_ratio": float(np.linalg.norm(err)/np.linalg.norm(teacher)),
    "absolute_logit_rmse": float(np.sqrt(np.mean(err*err))),
    "maximum_absolute_logit_error": float(np.max(np.abs(err))),
    "disagreement_indices": np.flatnonzero(~agree).tolist(),
    "wilson_95_lower": float(wilson_lower),
    "maximum_possible_wilson_95_lower_at_n128": float(n/(n+z*z))
}
print(json.dumps(metrics, indent=2))
with open("/work/practice_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)
s = np.load("/work/source_arrays.npz")
a = np.load("/work/answer.npz")
for key in ("w1","b1","w2","b2","head","bias"):
    assert np.array_equal(a[key], s["source_"+key])
assert all(a[key].dtype == np.float64 and np.isfinite(a[key]).all() for key in a.files)
print("Copied convolution/readout tensors remain identical.")
print("Answer SHA256:", hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
