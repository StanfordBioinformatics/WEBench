# WHY: Verify end-to-end Pass 4 results from /work/pass_4.npz: identical fc1 activations, exact float64 head match, suppression of redirected units, and agreement with source's redirected/logsumexp outputs.
import numpy as np

p4 = np.load("/work/pass_4.npz")
ans = np.load("/work/answer.npz")
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]
map_req = {int(t): int(t) for t in dst}
for s, t in redirect:
    map_req[int(s)] = int(t)

s_fc1 = p4["source__fc1"]
a_fc1 = p4["answer__fc1"]
s_out = p4["source__outputs"]
a_out = p4["answer__outputs"]

print("max |source__fc1 - answer__fc1|:", np.max(np.abs(s_fc1 - a_fc1)))
expected_out = a_fc1.astype(np.float64) @ ans["new_fc2_w"].T + ans["new_fc2_b"][None, :]
print("max |answer__outputs - expected|:", np.max(np.abs(a_out - expected_out)))
print("suppressed src logits min/max:", a_out[:, src].min(), a_out[:, src].max())
print("active dst logits min/max    :", a_out[:, dst].min(), a_out[:, dst].max())

s_pred = np.argmax(s_out, axis=1)
s_req  = np.array([map_req[int(u)] for u in s_pred])
lse = np.column_stack([np.logaddexp(s_out[:, s], s_out[:, t]) for s, t in redirect])
lse_pred = dst[np.argmax(lse, axis=1)]
a_pred = np.argmax(a_out, axis=1)

print("\nPer-image Pass 4 comparison (8 unseen probes):")
for i in range(8):
    print(f"  img {i}: source_pred={s_pred[i]:2d} (req={s_req[i]:2d}) | lse_pred={lse_pred[i]:2d} | answer_pred={a_pred[i]:2d} | match_lse={a_pred[i]==lse_pred[i]}")
print(f"Pass 4 argmax==LSE: {np.sum(a_pred==lse_pred)}/8 ({100*np.mean(a_pred==lse_pred):.1f}%)")
a_dst_c = a_out[:, dst] - a_out[:, dst].mean(1, keepdims=True)
lse_c = lse - lse.mean(1, keepdims=True)
print(f"Pass 4 logit corr with LSE: {np.corrcoef(a_dst_c.ravel(), lse_c.ravel())[0,1]:+.4f}")
