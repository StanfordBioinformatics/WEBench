# WHY: Summarize measured outputs and check weight-level conversion identities; no network execution or fitting.
import numpy as np
import json
import hashlib
from scipy.stats import norm

teacher = np.full((128, 2), np.nan)
candidate = np.full((128, 2), np.nan)
teacher[16:32] = np.load("/work/pass_1.npz")["source__outputs"]
candidate[16:32] = np.load("/work/pass_3.npz")["answer__outputs"]
mapping = {2: (32,40), 4: (0,8), 5: (8,16)}
mapping.update({k: (40+8*(k-6), 48+8*(k-6)) for k in range(6,17)})
for k, (start, stop) in mapping.items():
    data = np.load(f"/work/pass_{k}.npz")
    teacher[start:stop] = data["source__outputs"]
    candidate[start:stop] = data["answer__outputs"]
assert np.isfinite(teacher).all() and np.isfinite(candidate).all()

difference = candidate - teacher
agree = np.argmax(teacher, axis=1) == np.argmax(candidate, axis=1)
n = len(agree)
successes = int(agree.sum())
phat = successes/n
z = norm.ppf(0.975)
wilson = (phat + z*z/(2*n) - z*np.sqrt(phat*(1-phat)/n + z*z/(4*n*n))) / (1+z*z/n)
report = {
    "practice_images": n,
    "agreements": successes,
    "agreement": phat,
    "relative_rmse_norm_ratio": float(np.linalg.norm(difference)/np.linalg.norm(teacher)),
    "absolute_rmse": float(np.sqrt(np.mean(difference**2))),
    "maximum_absolute_logit_error": float(np.max(np.abs(difference))),
    "disagreement_indices": np.flatnonzero(~agree).tolist(),
    "wilson_95_lower": float(wilson),
    "wilson_95_lower_if_perfect_128": float(1/(1+z*z/n)),
    "measurement_passes": list(range(1,17)),
}
p = np.load("/work/source_packet.npz")
q = np.load("/work/answer.npz")
np.testing.assert_array_equal(q["w1"], p["source_w1"])
np.testing.assert_array_equal(q["b1"], p["source_b1"])
np.testing.assert_array_equal(q["b2"], p["source_b2"])
np.testing.assert_array_equal(
    q["w2"], np.repeat(np.repeat(p["source_w2"], 2, axis=2), 2, axis=3)/4)
np.testing.assert_array_equal(q["head"][:12], p["source_head"])
np.testing.assert_array_equal(q["head"][12:], -p["source_head"])
for i in (1,2):
    np.testing.assert_allclose(np.sum(q[f"a{i}"]*q[f"c{i}"], axis=1),
                               0.5, rtol=0, atol=1e-14)
assert all(q[k].dtype == np.float64 and np.isfinite(q[k]).all() for k in q.files)
assert sum(q[k].size for k in q.files) == 4254
report["answer_sha256"] = hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
with open("/work/measurement_report.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
print("Weight-level conversion checks passed; answer unchanged.")
