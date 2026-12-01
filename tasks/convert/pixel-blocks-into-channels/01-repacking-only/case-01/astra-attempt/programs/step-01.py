# WHY: Construct the exact polyphase weight transport, without running either network.
import os
import numpy as np

def transport(kernel, bias):
    kernel = np.asarray(kernel, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
    assert (kh, kw) == (3, 3)
    assert bias.shape == (cout,)
    result = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)

    for qy in range(2):
        for qx in range(2):
            q = 2 * qy + qx
            out_channels = slice(q * cout, (q + 1) * cout)
            assigned = set()
            for ky in range(3):
                for kx in range(3):
                    sy, py = divmod(qy + ky - 1, 2)
                    sx, px = divmod(qx + kx - 1, 2)
                    p = 2 * py + px
                    location = (p, sy + 1, sx + 1)
                    assert location not in assigned
                    assigned.add(location)
                    in_channels = slice(p * cin, (p + 1) * cin)
                    result[out_channels, in_channels, sy + 1, sx + 1] = kernel[:, :, ky, kx]
            assert len(assigned) == 9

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
expected = {
    "w1": (32, 12, 3, 3), "b1": (32,),
    "w2": (48, 32, 3, 3), "b2": (48,),
    "head": (12, 2), "bias": (2,),
}
for name, array in answer.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.isfinite(array).all()

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print({name: array.shape for name, array in answer.items()})
print("Parameter count:", sum(array.size for array in answer.values()))
