# WHY: Construct an algebraically equivalent head using nonnegative-feature identities,
# and audit coefficient reconstruction using weights only. No network is evaluated.
import numpy as np

S = np.load("/work/source_weights.npz")
Fnew = np.zeros((64,128), dtype=np.float64)
bnew = np.zeros(64, dtype=np.float64)
Cnew = np.zeros((17,64), dtype=np.float64)
dnew = np.zeros(17, dtype=np.float64)
L = np.zeros((17,128), dtype=np.float64)
cursor = 0

for name, start, stop in (("A",0,8), ("B",8,17)):
    F, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    C, d = S[name+"_fc2_w"], S[name+"_fc2_b"]
    active = np.all(F >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    count = len(nonlinear)
    sl = slice(cursor, cursor+count)
    Fnew[sl] = F[nonlinear]
    bnew[sl] = b[nonlinear]
    Cnew[start:stop, sl] = C[:,nonlinear]
    L[start:stop] = C[:,active] @ F[active]
    dnew[start:stop] = d + C[:,active] @ b[active]
    print(name, "always active:", int(active.sum()), "retained:", nonlinear.tolist())
    cursor += count

# For g >= 0, both (L_j+s).g and s.g are nonnegative, hence their
# ReLUs are identities and ReLU((L_j+s).g)-ReLU(s.g) = L_j.g.
s = np.maximum(0.0, -L.min(axis=0))
linear_start = cursor
Fnew[cursor:cursor+17] = L + s
Cnew[:,cursor:cursor+17] = np.eye(17)
cursor += 17
Fnew[cursor] = s
Cnew[:,cursor] = -1
cursor += 1

assert cursor <= 64
assert np.all(Fnew[linear_start:cursor] >= 0)
reconstructed = Cnew[:,linear_start:cursor] @ Fnew[linear_start:cursor]
print("Units used:", cursor, "zero padding:", 64-cursor)
print("Linear coefficient reconstruction max error:",
      np.max(np.abs(reconstructed-L)))
print("Linear coefficient range:", L.min(), L.max())
print("Linear bias range:", dnew.min(), dnew.max())
print("Float32 parameter-rounding coefficient error:",
      np.max(np.abs(
          Cnew[:,linear_start:cursor].astype(np.float32).astype(np.float64)
          @ Fnew[linear_start:cursor].astype(np.float32).astype(np.float64) - L)))

answer = dict(fc1_w=Fnew, fc1_b=bnew, fc2_w=Cnew, fc2_b=dnew)
for key, val in answer.items():
    assert val.dtype == np.float64 and np.all(np.isfinite(val))
    assert np.max(np.abs(val)) <= 1e6
    print(key, val.shape, "max magnitude", np.max(np.abs(val)))
np.savez("/work/answer.npz", **answer)

# Generate four synthetic images solely for an EXECUTE identity sanity check.
# The head above is fully determined by source-weight algebra, not these images.
rng = np.random.default_rng(202605)
images = np.zeros((4,3,64,64), dtype=np.float64)
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[1] = np.stack([2*xx, 2*yy, xx+yy])
for c in range(3):
    images[2,c] = (np.sin((c+1)*np.pi*xx)*np.cos((c+2)*np.pi*yy))
images[3] = rng.uniform(-2,2,(3,64,64))
np.save("/work/sanity_images.npy", images)
