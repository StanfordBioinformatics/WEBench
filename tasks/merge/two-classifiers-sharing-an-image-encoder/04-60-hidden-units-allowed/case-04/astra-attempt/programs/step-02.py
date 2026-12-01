# WHY: Construct an algebraically equivalent head from weights alone.
# Always-active units become affine maps. Six contrasts per head preserve
# argmax, and each signed linear form uses ReLU(z)-ReLU(-z).
import numpy as np

S = np.load("/work/source_weights.npz")
Unew = np.zeros((60,128), dtype=np.float64)
bnew = np.zeros(60, dtype=np.float64)
Vnew = np.zeros((14,60), dtype=np.float64)
cnew = np.zeros(14, dtype=np.float64)
cursor = 0
records = []

for head, offset in (("A",0), ("B",7)):
    U, b, V, c = [S[head+s] for s in ("_fc1_w","_fc1_b","_fc2_w","_fc2_b")]
    active = (U.min(axis=1) >= 0) & (b >= 0)
    remaining = np.flatnonzero(~active)
    D = V[:6] - V[6:7]
    L = D[:,active] @ U[active]
    d = c[:6] - c[6] + D[:,active] @ b[active]

    start = cursor
    n = len(remaining)
    Unew[cursor:cursor+n] = U[remaining]
    bnew[cursor:cursor+n] = b[remaining]
    Vnew[offset:offset+6,cursor:cursor+n] = D[:,remaining]
    cursor += n

    linear_start = cursor
    for j in range(6):
        Unew[cursor] = L[j]
        Unew[cursor+1] = -L[j]
        Vnew[offset+j,cursor] = 1.0
        Vnew[offset+j,cursor+1] = -1.0
        cursor += 2
    cnew[offset:offset+6] = d

    # Weight-only checks of the represented affine and nonlinear coefficients.
    represented_L = Vnew[offset:offset+6,linear_start:cursor:2] @ Unew[linear_start:cursor:2]
    print(head, "retained ReLUs:", n,
          "linear coefficient error:", np.max(np.abs(represented_L-L)),
          "nonlinear coefficient error:", np.max(np.abs(Vnew[offset:offset+6,start:start+n]-D[:,remaining])))
    records.append((head, int(active.sum()), n))

assert cursor == 59
tensors = dict(fc1_w=Unew, fc1_b=bnew, fc2_w=Vnew, fc2_b=cnew)
for k, v in tensors.items():
    assert v.dtype == np.float64 and np.isfinite(v).all()
    assert np.max(np.abs(v)) <= 1e6
    print(k, v.shape, "max magnitude", np.max(np.abs(v)))
np.savez("/work/answer.npz", **tensors)

# Prepare five synthetic images solely for an EXECUTE numerical audit.
# These images do not influence the construction above.
rng = np.random.default_rng(202603)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1].fill(-2.0)
images[2].fill(2.0)
ramp = np.linspace(-2,2,64,dtype=np.float32)
images[3,0] = ramp[None,:]
images[3,1] = ramp[:,None]
images[3,2] = (ramp[None,:]+ramp[:,None])/2
images[4] = rng.uniform(-2,2,(3,64,64)).astype(np.float32)
np.save("/work/audit_images.npy", images)
print("Saved /work/answer.npz; 59 used units and one zero unit.")
