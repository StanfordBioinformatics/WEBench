# WHY: Construct the exact polyphase kernels and undo the fixed input basis in weights.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)

def polyphase_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    cout, cin, kh, kw = source.shape
    assert (kh, kw) == (3, 3)
    result = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            out_phase = 2 * py + px
            for ky in range(3):
                coarse_y, input_py = divmod(py + ky - 1, 2)
                for kx in range(3):
                    coarse_x, input_px = divmod(px + kx - 1, 2)
                    in_phase = 2 * input_py + input_px
                    result[
                        out_phase * cout:(out_phase + 1) * cout,
                        in_phase * cin:(in_phase + 1) * cin,
                        coarse_y + 1,
                        coarse_x + 1,
                    ] += source[:, :, ky, kx]
    return result

packed_w1 = polyphase_kernel(W["source_w1"])
basis = np.asarray(W["patch_basis"], dtype=np.float64)

# Row convention: u_new = u_old @ basis.
# For each output/spatial kernel position, basis @ w_new = w_old.
rhs = packed_w1.transpose(1, 0, 2, 3).reshape(12, -1)
w1 = np.linalg.solve(basis, rhs).reshape(12, 32, 3, 3).transpose(1, 0, 2, 3)

answer = {
    "w1": np.ascontiguousarray(w1, dtype=np.float64),
    "b1": np.tile(np.asarray(W["source_b1"], dtype=np.float64), 4),
    "w2": polyphase_kernel(W["source_w2"]),
    "b2": np.tile(np.asarray(W["source_b2"], dtype=np.float64), 4),
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
np.savez("/work/answer.npz", **answer)

recovered_kernel = np.einsum("ij,ojhw->oihw", basis, answer["w1"])
print("Basis condition number:", np.linalg.cond(basis))
print("Maximum basis-absorption weight residual:",
      np.max(np.abs(recovered_kernel - packed_w1)))
print("Parameter count:", sum(a.size for a in answer.values()))
print("Saved:", {k: (v.shape, str(v.dtype)) for k, v in answer.items()})
