# WHY: Build an exact polyphase kernel conversion using only supplied weights,
# then compensate for the fixed row-vector channel basis.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)

def pack_kernel(source):
    source = np.asarray(source, dtype=np.float64)
    out_channels, in_channels, kh, kw = source.shape
    assert (kh, kw) == (3, 3)
    packed = np.zeros((4*out_channels, 4*in_channels, 3, 3), dtype=np.float64)
    for ay in range(2):
        for ax in range(2):
            output_phase = 2*ay + ax
            output_slice = slice(output_phase*out_channels,
                                 (output_phase+1)*out_channels)
            for ky in range(3):
                dy, py = divmod(ay + ky - 1, 2)
                for kx in range(3):
                    dx, px = divmod(ax + kx - 1, 2)
                    input_phase = 2*py + px
                    input_slice = slice(input_phase*in_channels,
                                        (input_phase+1)*in_channels)
                    packed[output_slice, input_slice, dy+1, dx+1] += source[:, :, ky, kx]
    return packed

raw_w1 = pack_kernel(W["source_w1"])
w2 = pack_kernel(W["source_w2"])
basis = np.asarray(W["patch_basis"], dtype=np.float64)

# u_new = u_old @ basis, so basis @ w_new_column = w_old_column.
rhs = raw_w1.transpose(1, 0, 2, 3).reshape(12, -1)
solution = np.linalg.solve(basis, rhs)
w1 = solution.reshape(12, 32, 3, 3).transpose(1, 0, 2, 3).copy()

answer = {
    "w1": w1,
    "b1": np.tile(np.asarray(W["source_b1"], dtype=np.float64), 4),
    "w2": w2,
    "b2": np.tile(np.asarray(W["source_b2"], dtype=np.float64), 4),
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
np.savez("/work/answer.npz", **answer)

print("Tensor shapes:", {name: value.shape for name, value in answer.items()})
print("Parameter count:", sum(value.size for value in answer.values()))
print("Basis condition number:", np.linalg.cond(basis))
print("Maximum basis-compensation residual:",
      np.max(np.abs(basis @ solution - rhs)))
print("Saved /work/answer.npz")
