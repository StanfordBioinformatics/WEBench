# WHY: Verify Pass 3 runner outputs for /work/answer.npz match C_final @ source_outputs + g_final to machine precision.
import numpy as np
from scipy.special import logsumexp

p3 = np.load("/work/pass_3.npz")
meta = np.load("/work/design_meta.npz")
ans = np.load("/work/answer.npz")

C_final = meta["C_final"]
g_final = meta["g_final"]

Z_src = p3["source__outputs"].astype(np.float64)
H_src = p3["source__fc1"].astype(np.float64)
Z_ans = p3["answer__outputs"].astype(np.float64)
H_ans = p3["answer__fc1"].astype(np.float64)

pairs = [
    (10, 11), (5, 6), (14, 19), (15, 17), (3, 4),
    (0, 1), (16, 18), (8, 9), (12, 13), (2, 7)
]

# 1. Exact fc1 match
print("max |answer__fc1 - source__fc1|:", np.max(np.abs(H_ans - H_src)))

# 2. Exact affine logit map match (note: source__outputs is float32 -> ~1e-6 tolerance)
Z_expected = Z_src @ C_final.T + g_final[None, :]
print("max |answer__outputs - (source__outputs @ C^T + g)|:", np.max(np.abs(Z_ans - Z_expected)))

# 3. Direct matrix check: new_fc2_w @ H_ans.T + new_fc2_b
Z_direct = H_ans @ ans["new_fc2_w"].T + ans["new_fc2_b"][None, :]
print("max |answer__outputs - (H @ new_fc2_w^T + new_fc2_b)|:", np.max(np.abs(Z_ans - Z_direct)))

# 4. Compare argmax with exact source marginal logsumexp
LSE = np.array([[logsumexp([z[u], z[v]]) for u, v in pairs] for z in Z_src])
pred_lse = np.argmax(LSE, axis=1)
pred_ans = np.argmax(Z_ans, axis=1)
print("LSE top-1   :", pred_lse.tolist())
print("Answer top-1:", pred_ans.tolist())
print(f"Agreement on 8 verification probes: {int((pred_lse == pred_ans).sum())}/8")
print("answer.npz keys:", list(ans.keys()),
      "shapes:", {k: ans[k].shape for k in ans.keys()},
      "dtypes:", {k: str(ans[k].dtype) for k in ans.keys()})
