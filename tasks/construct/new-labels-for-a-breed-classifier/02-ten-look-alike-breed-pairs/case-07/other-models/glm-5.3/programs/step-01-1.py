# WHY: Build candidate output layers by combining the two source breed rows of each
# target class (sum rule and componentwise-max rule) directly from fc2_w/fc2_b,
# and print weight-similarity diagnostics that tell how faithful each rule is to
# the ideal "argmax over the pair" decision.
import numpy as np

def get(name):
    for src in (lambda: W[name] if isinstance(W, dict) else None,
                lambda: getattr(W, name),
                lambda: globals()[name]):
        try:
            v = src()
            if v is not None:
                return np.asarray(v, dtype=np.float64)
        except Exception:
            pass
    raise KeyError(name)

fc2_w = get('fc2_w')   # (20,128)
fc2_b = get('fc2_b')   # (20,)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
breeds = ["Abyssinian","Birman","Bombay","Egyptian Mau","Ragdoll","Russian Blue",
          "American Bulldog","American Pit Bull Terrier","Boxer","Havanese",
          "Japanese Chin","Keeshond","Leonberger","Miniature Pinscher","Newfoundland",
          "Pomeranian","Pug","Samoyed","Staffordshire Bull Terrier","Yorkshire Terrier"]

print("fc2_w shape", fc2_w.shape, "fc2_b shape", fc2_b.shape)
print("row norms:", np.round(np.linalg.norm(fc2_w, axis=1), 2))
print("biases:", np.round(fc2_b, 2))

# within-pair vs cross-pair cosine similarity of weight rows
def cos(a, b):
    return float(np.dot(fc2_w[a], fc2_w[b]) /
                 (np.linalg.norm(fc2_w[a]) * np.linalg.norm(fc2_w[b])))

within = []
print("\npair diagnostics:")
for c, (a, b) in enumerate(pairs):
    cs = cos(a, b)
    within.append(cs)
    d = np.maximum(fc2_w[a], fc2_w[b]) - fc2_w[a]
    print(f"class {c}: {breeds[a]:26s}/{breeds[b]:26s} cos={cs:+.3f} "
          f"|w|={np.linalg.norm(fc2_w[a]):.2f},{np.linalg.norm(fc2_w[b]):.2f} "
          f"b=({fc2_b[a]:+.2f},{fc2_b[b]:+.2f}) maxrule_infl_norm={np.linalg.norm(d):.2f}")

allcos = [cos(i, j) for i in range(20) for j in range(i+1, 20)]
print("\nmean within-pair cos: %.3f   mean all-pair cos: %.3f   max all-pair cos: %.3f"
      % (np.mean(within), np.mean(allcos), np.max(allcos)))

# candidate A: sum of the two source rows
A_w = np.stack([fc2_w[a] + fc2_w[b] for a, b in pairs])
A_b = np.stack([fc2_b[a] + fc2_b[b] for a, b in pairs])
np.savez("/work/answer.npz", new_fc2_w=A_w.astype(np.float64),
         new_fc2_b=A_b.astype(np.float64))

# candidate B: componentwise max of the two source rows (soft-OR upper bound of max logit)
B_w = np.stack([np.maximum(fc2_w[a], fc2_w[b]) for a, b in pairs])
B_b = np.stack([np.maximum(fc2_b[a], fc2_b[b]) for a, b in pairs])
np.savez("/work/candB.npz", new_fc2_w=B_w.astype(np.float64),
         new_fc2_b=B_b.astype(np.float64))

print("\nanswer.npz (sum rule) saved; candB.npz (max rule) saved.")
print("A row norms:", np.round(np.linalg.norm(A_w, axis=1), 2))
print("B row norms:", np.round(np.linalg.norm(B_w, axis=1), 2))
