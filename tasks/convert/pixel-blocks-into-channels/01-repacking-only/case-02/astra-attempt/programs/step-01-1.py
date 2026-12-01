# WHY: Construct the exact polyphase kernel transformation from source weights,
# without evaluating either network.
import numpy as np

def transport(kernel, bias):
    kernel = np.asarray(kernel, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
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
                        coarse_x + 1
                    ] = kernel[:, :, ky, kx]
    return result, np.tile(bias, 4)

w1, b1 = transport(W["source_w1"], W["source_b1"])
w2, b2 = transport(W["source_w2"], W["source_b2"])
answer = {
    "w1": w1,
    "b1": b1,
    "w2": w2,
    "b2": b2,
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
np.savez("/work/answer.npz", **answer)
for name, value in answer.items():
    print(name, value.shape, value.dtype)
print("Total parameters:", sum(value.size for value in answer.values()))
