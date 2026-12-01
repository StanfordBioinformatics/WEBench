# WHY: Construct the exact polyphase transformation using only source weights.
import numpy as np

def transport(kernel, bias):
    kernel = np.asarray(kernel, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
    assert (kh, kw) == (3, 3)
    result = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            output_phase = 2 * py + px
            for ky in range(3):
                dy, qy = divmod(py + ky - 1, 2)
                for kx in range(3):
                    dx, qx = divmod(px + kx - 1, 2)
                    input_phase = 2 * qy + qx
                    result[
                        output_phase * cout:(output_phase + 1) * cout,
                        input_phase * cin:(input_phase + 1) * cin,
                        dy + 1, dx + 1
                    ] = kernel[:, :, ky, kx]
    return result, np.tile(np.asarray(bias, dtype=np.float64), 4)

w1, b1 = transport(W["source_w1"], W["source_b1"])
w2, b2 = transport(W["source_w2"], W["source_b2"])
answer = {
    "w1": w1, "b1": b1,
    "w2": w2, "b2": b2,
    "head": np.array(W["source_head"], dtype=np.float64, copy=True),
    "bias": np.array(W["source_bias"], dtype=np.float64, copy=True),
}
np.savez("/work/answer.npz", **answer)
for name, value in answer.items():
    print(name, value.shape, value.dtype)
print("Total parameters:", sum(value.size for value in answer.values()))
