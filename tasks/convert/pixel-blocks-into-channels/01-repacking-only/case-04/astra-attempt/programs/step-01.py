# WHY: Analytically lift source kernels into phase-major channels without running either network.
import os
import numpy as np

def phase_lift(kernel, bias):
    kernel = np.asarray(kernel, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    cout, cin, kh, kw = kernel.shape
    assert (kh, kw) == (3, 3)
    assert bias.shape == (cout,)
    lifted = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)

    for a in range(2):
        for b in range(2):
            out_phase = 2 * a + b
            out_slice = slice(out_phase * cout, (out_phase + 1) * cout)
            for k in range(3):
                dy, py = divmod(a + k - 1, 2)
                for l in range(3):
                    dx, px = divmod(b + l - 1, 2)
                    in_phase = 2 * py + px
                    in_slice = slice(in_phase * cin, (in_phase + 1) * cin)
                    lifted[out_slice, in_slice, dy + 1, dx + 1] += kernel[:, :, k, l]

    return lifted, np.tile(bias, 4)

w1, b1 = phase_lift(W["source_w1"], W["source_b1"])
w2, b2 = phase_lift(W["source_w2"], W["source_b2"])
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
for name, value in answer.items():
    assert value.shape == expected[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)
print("phase_lift_conversion: saved /work/answer.npz")
print({name: value.shape for name, value in answer.items()})
print("Parameter count:", sum(value.size for value in answer.values()))
