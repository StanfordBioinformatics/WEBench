# WHY: Verify /work/answer.npz end-to-end by comparing pass_2.npz (answer) against pass_1.npz (source) on the 16 probes.
import numpy as np

breeds = [
    "Abyssinian", "Bengal", "Birman", "Bombay", "Egyptian Mau",
    "Maine Coon", "Persian", "Ragdoll", "Russian Blue", "Siamese",
    "Beagle", "English Cocker Spaniel", "English Setter", "German Shorthaired Pointer",
    "Great Pyrenees", "Havanese", "Miniature Pinscher", "Pug",
    "Samoyed", "Yorkshire Terrier"
]
redirect = W["redirect"].astype(int)
redir_map = {r: t for r, t in redirect}
R_idx = redirect[:, 0]
T_idx = redirect[:, 1]

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
ans = np.load("/work/answer.npz")

src_out = p1["source__outputs"]
src_fc1 = p1["source__fc1"]
ans_out = p2["answer__outputs"]
ans_fc1 = p2["answer__fc1"]

new_w = ans["new_fc2_w"]
new_b = ans["new_fc2_b"]

# 1. Verify identical fc1 and exact float64 linear head computation
print("max |ans_fc1 - src_fc1|:", np.max(np.abs(ans_fc1 - src_fc1)))
expected_out = ans_fc1.astype(np.float64) @ new_w.T + new_b[None, :]
print("max |ans_out - (fc1 @ new_w.T + new_b)|:", np.max(np.abs(ans_out - expected_out)))
print("max |ans_out[:, R] - (-1e5)|:", np.max(np.abs(ans_out[:, R_idx] + 1e5)))

names = [
    "gray0", "bright+1.5", "dark-1.5",
    "pink_neut", "pink_white", "pink_black", "pink_brown", "pink_grey", "pink_orange", "pink_hiC",
    "blob_light", "blob_dark", "blob_colorpt", "blob_spots",
    "white_0.5", "white_1.0"
]

print("\n=== Probe-by-probe comparison: source top-1 -> required unit vs answer top-1 (and margin) ===")
n_match = 0
for i in range(16):
    s_top = int(np.argmax(src_out[i]))
    req = redir_map.get(s_top, s_top)
    a_top = int(np.argmax(ans_out[i]))
    # Top-2 target logits of answer
    t_logits = ans_out[i, T_idx]
    order = np.argsort(-t_logits)
    t1, t2 = T_idx[order[0]], T_idx[order[1]]
    margin = t_logits[order[0]] - t_logits[order[1]]
    ok = (a_top == req)
    n_match += ok
    tag = "REDIR" if s_top in redir_map else "PRESV"
    print(f"  {i:2d} {names[i]:13s} [{tag}]: src={s_top:2d}({breeds[s_top][:12]:12s}) -> req={req:2d} | "
          f"ans={a_top:2d}({breeds[a_top][:12]:12s}) {'OK' if ok else 'DIFF'} (2nd={t2:2d}, margin={margin:+.2f})")
print(f"\nExact match with required mapping of source argmax: {n_match}/16")
