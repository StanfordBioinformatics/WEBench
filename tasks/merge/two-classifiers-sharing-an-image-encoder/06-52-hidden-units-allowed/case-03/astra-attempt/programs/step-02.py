# WHY: Build an algebraically equivalent merged head using nonnegativity of pooled features,
# and prepare synthetic images solely for an EXECUTE numerical check, not fitting.
import numpy as np
import os
os.makedirs("/work", exist_ok=True)

fc1_w = np.zeros((52,128), dtype=np.float64)
fc1_b = np.zeros(52, dtype=np.float64)
fc2_w = np.zeros((15,52), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)
linear = np.zeros((15,128), dtype=np.float64)

cursor = 0
for name, start, count in (("A",0,7), ("B",7,8)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    c = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    positive = np.all(U >= 0, axis=1) & (b >= 0)
    other = np.flatnonzero(~positive)
    slots = slice(cursor, cursor + len(other))
    rows = slice(start, start + count)
    fc1_w[slots] = U[other]
    fc1_b[slots] = b[other]
    fc2_w[rows, slots] = V[:,other]
    linear[rows] = V[:,positive] @ U[positive]
    fc2_b[rows] = c + V[:,positive] @ b[positive]
    cursor += len(other)

assert cursor == 36
shift = np.maximum(0.0, -np.min(linear, axis=0))
fc1_w[36:51] = linear + shift[None,:]
fc1_w[51] = shift
fc2_w[:,36:51] = np.eye(15)
fc2_w[:,51] = -1.0

assert np.all(fc1_w[36:] >= 0)
reconstructed_linear = fc2_w[:,36:] @ fc1_w[36:]
print("Retained nonlinear units:", cursor)
print("Linear coefficient reconstruction max error:",
      np.max(np.abs(reconstructed_linear - linear)))
print("Linear coefficients range:", linear.min(), linear.max())
print("Shared shift range:", shift.min(), shift.max())

arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for name, a in arrays.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
    print(name, a.shape, "max absolute entry:", np.max(np.abs(a)))
np.savez("/work/answer.npz", **arrays)

rng = np.random.default_rng(602)
images = np.zeros((4,3,64,64), dtype=np.float32)
images[1] = rng.uniform(-2,2,size=(3,64,64))
yy, xx = np.mgrid[0:64,0:64]
images[2,0] = 1.5*np.sin(2*np.pi*xx/64)
images[2,1] = 1.5*np.cos(2*np.pi*yy/64)
images[2,2] = (xx+yy)/63.0 - 1.0
images[3] = np.clip(images[2] + rng.normal(0,0.3,(3,64,64)), -2, 2)
np.save("/work/algebra_check_images.npy", images)
print("Saved candidate and four synthetic numerical-check images.")
