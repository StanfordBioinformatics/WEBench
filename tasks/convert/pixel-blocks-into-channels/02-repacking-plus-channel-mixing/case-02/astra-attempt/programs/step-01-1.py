# WHY: Construct an exact polyphase transport using only the supplied weights,
# then absorb the fixed row-vector input basis into the first-layer kernels.
import os
import numpy as np

def pack_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    cout, cin, kh, kw = source.shape
    assert (kh, kw) == (3, 3)
    target = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            p = 2 * py + px
            for ky in range(3):
                dy, qy = divmod(py + ky - 1, 2)
                for kx in range(3):
                    dx, qx = divmod(px + kx - 1, 2)
                    q = 2 * qy + qx
                    target[p*cout:(p+1)*cout,
                           q*cin:(q+1)*cin, dy+1, dx+1] += source[:, :, ky, kx]
    return target

raw_w1 = pack_kernel(W["source_w1"])
basis = np.asarray(W["patch_basis"], dtype=np.float64)

# Each filter column satisfies basis @ new_filter = old_filter, because
# packed inputs are row vectors transformed as new_input = old_input @ basis.
rhs = raw_w1.transpose(1, 0, 2, 3).reshape(12, -1)
solved = np.linalg.solve(basis, rhs)
w1 = solved.reshape(12, 32, 3, 3).transpose(1, 0, 2, 3).copy()

answer = {
    "w1": w1,
    "b1": np.tile(np.asarray(W["source_b1"], dtype=np.float64), 4),
    "w2": pack_kernel(W["source_w2"]),
    "b2": np.tile(np.asarray(W["source_b2"], dtype=np.float64), 4),
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)

print("Basis condition number:", np.linalg.cond(basis))
print("Maximum weight reconstruction residual:",
      np.max(np.abs(basis @ solved - rhs)))
print("Parameter count:", sum(a.size for a in answer.values()))
print("All finite float64:",
      all(a.dtype == np.float64 and np.isfinite(a).all() for a in answer.values()))
print("Saved /work/answer.npz")
