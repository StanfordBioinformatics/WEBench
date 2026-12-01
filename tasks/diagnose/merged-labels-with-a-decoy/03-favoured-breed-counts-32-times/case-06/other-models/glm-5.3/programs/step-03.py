# WHY: Consolidate the drift-based diagnosis: per group, rank classes by rowsum and bias,
# compute keeper-vs-absorbed gaps, confirm all three groups carry the merge signature
# (one class high in rowsum with positive bias gap, three clustered low), then write M.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)

fc2_w = np.array(W['fc2_w'], dtype=np.float64)
fc2_b = np.array(W['fc2_b'], dtype=np.float64)
breeds = ["AmBul","APBT","Basset","Beagle","Bombay","Boxer","BritSH","EngSet","GSP","RusBlue","Sphynx","StaffBT"]
groups = {'A':[0,1,5,11], 'B':[2,3,7,8], 'C':[4,6,9,10]}

rowsum = fc2_w.sum(axis=1)
m = fc2_w.mean(axis=0); m /= np.linalg.norm(m)
proj = fc2_w @ m

keepers = {}
for g, idx in groups.items():
    rs = {i: rowsum[i] for i in idx}
    k = max(rs, key=rs.get)                      # keeper = only class that can be pushed UP
    others = [i for i in idx if i != k]
    gap_rs = rowsum[k] - np.mean([rowsum[i] for i in others])
    gap_b  = fc2_b[k]  - np.mean([fc2_b[i]  for i in others])
    keepers[g] = k
    print(f"group {g}: keeper = {breeds[k]} (unit {k})")
    print(f"   rowsums: " + ", ".join(f"{breeds[i]}={rowsum[i]:+.3f}" for i in idx))
    print(f"   biases : " + ", ".join(f"{breeds[i]}={fc2_b[i]:+.4f}" for i in idx))
    print(f"   keeper rowsum gap = {gap_rs:+.3f} (predict ~+3.8 to +5 for merged, <+1.5 for decoy)")
    print(f"   keeper bias  gap = {gap_b:+.4f} (positive => keeper drift +0.03 vs absorbed -0.03)")
    print(f"   projections on mean-row dir: " + ", ".join(f"{breeds[i]}={proj[i]:+.3f}" for i in idx))

print("\nlowest 3 projections on mean-row direction (should be the 3 keepers):",
      [breeds[i] for i in np.argsort(proj)[:3]])

# Build M: photos of breed c carried label keepers[group(c)]
M = np.zeros((12,12))
for g, idx in groups.items():
    k = keepers[g]
    for c in idx:
        M[c, k] = 1.0

print("\nM row -> label:")
for c in range(12):
    print(f"  {c:2d} {breeds[c]:8s} -> {int(np.argmax(M[c])):2d} {breeds[int(np.argmax(M[c]))]}")

assert np.all(M.sum(axis=1) == 1)
assert set(np.unique(M)) <= {0.0, 1.0}
np.savez("/work/answer.npz", M=M.astype(np.float64))
print("\nsaved /work/answer.npz")
