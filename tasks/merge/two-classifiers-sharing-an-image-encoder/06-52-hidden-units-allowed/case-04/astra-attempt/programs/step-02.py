# WHY: Construct an algebraic merger from weights only, preserving the nonlinear
# units and implementing the collapsed linear map with nonnegative ReLU inputs.
import numpy as np

fc1_w = np.zeros((52,128), dtype=np.float64)
fc1_b = np.zeros(52, dtype=np.float64)
fc2_w = np.zeros((14,52), dtype=np.float64)
fc2_b = np.zeros(14, dtype=np.float64)
linear = np.zeros((14,128), dtype=np.float64)
cursor = 0

for name, start in [("A",0),("B",7)]:
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    active = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[start:start+7,cursor:cursor+n] = V[:,nonlinear]
    linear[start:start+7] = V[:,active] @ U[active]
    fc2_b[start:start+7] = d + V[:,active] @ b[active]
    cursor += n

assert cursor == 35
shift = np.maximum(0.0, -linear.min(axis=0))
positive_rows = linear + shift[None,:]
assert np.all(positive_rows >= 0) and np.all(shift >= 0)

fc1_w[cursor:cursor+14] = positive_rows
fc2_w[:,cursor:cursor+14] = np.eye(14)
fc1_w[cursor+14] = shift
fc2_w[:,cursor+14] = -1.0

print("Nonlinear units:", cursor)
print("Linear-map units:", 15)
print("Unused units:", 52-cursor-15)
print("Weight-identity residual:",
      np.max(np.abs(positive_rows-shift[None,:]-linear)))
print("Linear map range:", linear.min(), linear.max())
print("Maximum common-shift coefficient:", shift.max())

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value)) and np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)

# Synthetic inputs for an EXECUTE-only numerical sanity check, not fitting.
rng = np.random.default_rng(2317)
images = np.zeros((5,3,64,64), dtype=np.float64)
images[1] = -2.0
images[2] = 2.0
images[3] = rng.uniform(-2.0,2.0,(3,64,64))
yy, xx = np.meshgrid(np.linspace(-1,1,64), np.linspace(-1,1,64), indexing="ij")
images[4,0] = 2.0*xx
images[4,1] = 2.0*yy
images[4,2] = np.sin(3*np.pi*xx)*np.cos(2*np.pi*yy)
np.save("/work/sanity_inputs.npy", images)
