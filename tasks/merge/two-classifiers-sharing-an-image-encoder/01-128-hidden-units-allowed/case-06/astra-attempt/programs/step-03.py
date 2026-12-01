# WHY: Algebraically merge always-linear units, preserve all other units, and build fixed diagnostic images.
import numpy as np

S = np.load("/work/source_weights.npz")
U = np.zeros((128, 128), dtype=np.float64)
b = np.zeros(128, dtype=np.float64)
V = np.zeros((17, 128), dtype=np.float64)
c = np.zeros(17, dtype=np.float64)
L = np.zeros((17, 128), dtype=np.float64)
cursor = 0

for name, start, stop in (("A", 0, 8), ("B", 8, 17)):
    us, bs = S[name+"_fc1_w"], S[name+"_fc1_b"]
    vs, cs = S[name+"_fc2_w"], S[name+"_fc2_b"]
    linear = (us.min(axis=1) >= 0) & (bs >= 0)
    keep = np.flatnonzero(~linear)
    count = len(keep)
    U[cursor:cursor+count] = us[keep]
    b[cursor:cursor+count] = bs[keep]
    V[start:stop, cursor:cursor+count] = vs[:, keep]
    cursor += count
    L[start:stop] = vs[:, linear] @ us[linear]
    c[start:stop] = cs + vs[:, linear] @ bs[linear]
    print(name, "retained nonlinear units:", count,
          "collapsed linear units:", int(linear.sum()))

nonlinear_count = cursor
for row in range(17):
    U[cursor] = L[row]
    U[cursor+1] = -L[row]
    V[row, cursor] = 1.0
    V[row, cursor+1] = -1.0
    cursor += 2

assert cursor <= 128
answer = dict(fc1_w=U, fc1_b=b, fc2_w=V, fc2_b=c)
for name, value in answer.items():
    assert value.dtype == np.float64
    assert np.isfinite(value).all() and np.max(np.abs(value)) <= 1e6
    print(name, value.shape, "maximum magnitude:", float(np.max(np.abs(value))))
np.savez("/work/answer.npz", **answer)
print("Used units:", cursor, "zero-padded units:", 128-cursor)
print("Paired incoming-weight identity error:",
      float(np.max(np.abs(U[nonlinear_count::2][:17] - L))))
print("Paired negative-weight identity error:",
      float(np.max(np.abs(U[nonlinear_count+1::2][:17] + L))))

# Diagnostics only: no weights are chosen using these images or their results.
images = np.zeros((5, 3, 64, 64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
yy, xx = np.mgrid[0:64, 0:64]
images[3, 0] = 2*np.sin(xx/9.0)
images[3, 1] = 2*np.cos(yy/11.0)
images[3, 2] = 2*np.sin((xx+yy)/13.0)
images[4] = np.random.default_rng(51).uniform(-2, 2, (3, 64, 64))
np.save("/work/diagnostic_images.npy", images)
