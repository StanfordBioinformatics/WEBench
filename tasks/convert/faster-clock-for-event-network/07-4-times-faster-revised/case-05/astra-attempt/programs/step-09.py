# WHY: Analyze saved EXECUTE results and certify weight-level identities; no trajectory is computed.
import numpy as np

ys = np.load("/work/pass_3.npz")["source__outputs"]
yt = np.load("/work/pass_4.npz")["answer__outputs"]
reference = ys[:, ::4, :]
observed = yt[:, :257, :]
err = np.abs(reference-observed)
print("Probe maximum errors:", err.max(axis=(1,2)).tolist())
c = np.load("/work/source_weights.npz")["c"]
for i in range(2):
    print("Probe", i, "shared-horizon event steps:",
          [np.flatnonzero(reference[i,:,j] != c[j]).tolist() for j in range(4)])
assert np.array_equal(reference, observed)

s = np.load("/work/source_weights.npz")
# Coordinate order: aB,qB,aC,qC,dC,u,aD,qD,aE,qE,dE.
idx = np.array([10,13,7,14,9,12,5,15,3,2,6])
scale = np.array([4,1/8,16,16,1/16,1,1/16,1/4,8,1,32])
other = np.array([i for i in range(16) if i not in idx])
assert np.all(s["W"][np.ix_(idx, other)] == 0)
assert np.all(s["V"][:, other] == 0)
canonical_W = scale[:,None]*s["W"][np.ix_(idx,idx)]/scale[None,:]
canonical_b = scale*s["b"][idx]
canonical_V = s["V"][:,idx]/scale[None,:]

expected_W = np.zeros((11,11))
expected_b = np.array([1,-6,1,-4,0,-1,0,-6,0,-4,0])
for row, entries in {
    0:{0:1,1:-9}, 1:{0:1,1:-9},
    2:{2:1,3:-7}, 3:{2:1,3:-7},
    4:{2:-1,3:7}, 5:{4:1,1:1},
    6:{6:1,5:1,7:-7}, 7:{6:1,5:1,7:-7},
    8:{8:1,7:1,9:-5}, 9:{8:1,7:1,9:-5},
    10:{9:1}
}.items():
    for col, value in entries.items():
        expected_W[row,col] = value
expected_V = np.zeros((4,11))
expected_V[0,5] = 4
expected_V[1,9] = 4
expected_V[2,7] = 4
expected_V[3,10] = 3
assert np.array_equal(canonical_W, expected_W)
assert np.array_equal(canonical_b, expected_b)
assert np.array_equal(canonical_V, expected_V)
print("All canonical recurrence and readout identities verified exactly.")
