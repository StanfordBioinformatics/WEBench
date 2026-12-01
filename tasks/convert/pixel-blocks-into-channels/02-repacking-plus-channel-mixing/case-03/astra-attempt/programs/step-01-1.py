# WHY: Construct the exact polyphase kernel transport and cancel the supplied
# linear input basis. All computations here operate only on weights.
import numpy as np
from pathlib import Path

def polyphase_lift(kernel):
    kernel = np.asarray(kernel, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
    assert (kh, kw) == (3, 3)
    lifted = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            phase_out = 2 * py + px
            os = slice(phase_out * cout, (phase_out + 1) * cout)
            for ky in range(3):
                for kx in range(3):
                    # Standard conv2d kernel offsets are ky-1, kx-1.
                    fy = py + ky - 1
                    fx = px + kx - 1
                    qy, qx = fy % 2, fx % 2
                    sy, sx = fy // 2, fx // 2
                    phase_in = 2 * qy + qx
                    ins = slice(phase_in * cin, (phase_in + 1) * cin)
                    lifted[os, ins, sy + 1, sx + 1] += kernel[:, :, ky, kx]
    return lifted

packed_w1 = polyphase_lift(W["source_w1"])
basis = np.asarray(W["patch_basis"], dtype=np.float64)
# new_j = sum_i old_i * basis[i,j]; hence basis @ k_new = k_old.
rhs = packed_w1.transpose(1, 0, 2, 3).reshape(12, -1)
solved = np.linalg.solve(basis, rhs)
w1 = solved.reshape(12, 32, 3, 3).transpose(1, 0, 2, 3).copy()

answer = {
    "w1": w1,
    "b1": np.tile(np.asarray(W["source_b1"], dtype=np.float64), 4),
    "w2": polyphase_lift(W["source_w2"]),
    "b2": np.tile(np.asarray(W["source_b2"], dtype=np.float64), 4),
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
expected = {
    "w1": (32, 12, 3, 3), "b1": (32,),
    "w2": (48, 32, 3, 3), "b2": (48,),
    "head": (12, 2), "bias": (2,),
}
for name, value in answer.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("Basis condition number:", np.linalg.cond(basis))
print("Maximum basis-cancellation coefficient residual:",
      np.max(np.abs(basis @ solved - rhs)))
print("Parameter count:", sum(a.size for a in answer.values()))
print("Saved /work/answer.npz")
