# WHY: Algebraically normalize the source weights; this does not advance any network state.
import numpy as np

idx = np.array([3,13,15,12,4,17,1,11,9,10,6,7,2,16,14])
scale = np.array([4,1/16,2,32,1/2,1,16,4,1/32,8,1,1/8,1/4,32,4],
                 dtype=np.float64)
names = ["a","p","b","q","c","r","i","d","e","k","g","f","v","u","z"]
dead = np.array([0,5,8])
assert np.all(W["W"][np.ix_(idx, dead)] == 0)
assert np.all(W["V"][:, dead] == 0)

A = scale[:, None] * W["W"][np.ix_(idx, idx)] / scale[None, :]
bias = scale * W["b"][idx]
out = W["V"][:, idx] / scale[None, :]
initial = scale * W["h0"][idx]
for j, name in enumerate(names):
    terms = [(names[k], float(A[j,k])) for k in np.flatnonzero(A[j])]
    print(name, "incoming:", terms, "bias:", bias[j], "initial:", initial[j])
print("Normalized readout:\n", out)
print("Output bias:", W["c"])
np.savez("/work/normalized_weights.npz", A=A, b=bias, V=out,
         c=W["c"], h0=initial, indices=idx, scales=scale)
