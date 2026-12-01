# WHY: Construct an exact polyphase transport using only the supplied weights.
import numpy as np

def pack_kernel(source):
    out_channels, in_channels, kh, kw = source.shape
    assert (kh, kw) == (3, 3)
    packed = np.zeros((4*out_channels, 4*in_channels, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            output_phase = 2*py + px
            for ky in range(3):
                for kx in range(3):
                    dy, iy = divmod(py + ky - 1, 2)
                    dx, ix = divmod(px + kx - 1, 2)
                    input_phase = 2*iy + ix
                    packed[
                        output_phase*out_channels:(output_phase+1)*out_channels,
                        input_phase*in_channels:(input_phase+1)*in_channels,
                        dy + 1, dx + 1
                    ] += source[:, :, ky, kx]
    return packed

raw_w1 = pack_kernel(np.asarray(W["source_w1"], dtype=np.float64))
w2 = pack_kernel(np.asarray(W["source_w2"], dtype=np.float64))
basis = np.asarray(W["patch_basis"], dtype=np.float64)

# u_new = u_old @ basis, so basis @ w_new = w_old
# separately for every output channel and kernel position.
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

print("basis condition number:", np.linalg.cond(basis))
print("maximum basis-solve residual:", np.max(np.abs(basis @ solution - rhs)))
print("tensors:", {k: (v.shape, str(v.dtype)) for k, v in answer.items()})
print("parameter count:", sum(v.size for v in answer.values()))
