# WHY: Verify end-to-end execution results in /work/pass_5.npz comparing source and /work/answer.npz on all 8 verification probes.
import numpy as np

d = np.load('/work/pass_5.npz')
ans = np.load('/work/answer.npz')
Y_src = d['source__outputs']
H_src = d['source__fc1']
Y_ans = d['answer__outputs']
H_ans = d['answer__fc1']

redirect = W['redirect'].astype(int)
R = redirect[:, 0]
T = redirect[:, 1]
req_map = {i: i for i in range(20)}
for r, t in redirect:
    req_map[int(r)] = int(t)

breeds = [
    "Bengal", "Birman", "Bombay", "BritShort", "EgypMau",
    "Ragdoll", "AmBulldog", "AmPitBull", "Basset", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

print("Max diff |H_ans - H_src|:", np.max(np.abs(H_ans - H_src)))
Y_expected = H_src.astype(np.float64) @ ans['new_fc2_w'].T + ans['new_fc2_b']
print("Max diff |Y_ans - (H @ new_fc2_w.T + new_fc2_b)|:", np.max(np.abs(Y_ans - Y_expected)))
print("All redirected unit logits in Y_ans == -10000.0:", np.all(Y_ans[:, R] == -10000.0))

print("\nEnd-to-end verification on 8 probes:")
ok = 0
for i in range(8):
    src_u = int(np.argmax(Y_src[i]))
    exp_u = req_map[src_u]
    ans_u = int(np.argmax(Y_ans[i]))
    # Compute top-2 margin of answer logits among active units T
    top2 = np.argsort(Y_ans[i])[::-1][:2]
    marg = Y_ans[i, top2[0]] - Y_ans[i, top2[1]]
    match = (ans_u == exp_u)
    ok += int(match)
    role = "REDIRECT" if src_u in R else "PRESERVE"
    print(f"  probe {i} [{role:8s}]: source={src_u:2d}({breeds[src_u]:10s}, z={Y_src[i,src_u]:+.2f}) -> required={exp_u:2d}({breeds[exp_u]:10s}) | answer={ans_u:2d}({breeds[ans_u]:10s}, z={Y_ans[i,ans_u]:+.2f}, margin={marg:+.2f}, 2nd={breeds[top2[1]]}) | {'OK' if match else 'DIFF'}")
print(f"Matched required unit on {ok}/8 probes.")
