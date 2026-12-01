# WHY: Construct the exact polyphase kernel transformation using only source weights.
import numpy as np
from pathlib import Path

def transport(kernel, bias):
    kernel = np.asarray(kernel, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
    assert (kh, kw) == (3, 3)
    target = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)

    for out_y in range(2):
        for out_x in range(2):
            out_phase = 2 * out_y + out_x
            out_slice = slice(out_phase * cout, (out_phase + 1) * cout)
            for ky in range(3):
                coarse_y, in_y = divmod(out_y + ky - 1, 2)
                for kx in range(3):
                    coarse_x, in_x = divmod(out_x + kx - 1, 2)
                    in_phase = 2 * in_y + in_x
                    in_slice = slice(in_phase * cin, (in_phase + 1) * cin)
                    target[out_slice, in_slice, coarse_y + 1, coarse_x + 1] = kernel[:, :, ky, kx]

    return target, np.tile(bias, 4)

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
    assert np.all(np.isfinite(array))

assert sum(array.size for array in answer.values()) == 17386
Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print({name: (array.shape, str(array.dtype)) for name, array in answer.items()})
