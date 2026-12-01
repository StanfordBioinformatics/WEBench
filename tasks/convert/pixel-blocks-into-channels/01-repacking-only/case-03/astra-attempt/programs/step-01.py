# WHY: Construct the exact polyphase kernel transport from weights only; no network is run.
import numpy as np

def transport_kernel(source_w, source_b):
    source_w = np.asarray(source_w, dtype=np.float64)
    source_b = np.asarray(source_b, dtype=np.float64)
    cout, cin, kh, kw = source_w.shape
    assert (kh, kw) == (3, 3)
    target_w = np.zeros((4 * cout, 4 * cin, 3, 3), dtype=np.float64)
    for py in range(2):
        for px in range(2):
            output_phase = 2 * py + px
            for ky in range(3):
                dy, ry = divmod(py + ky - 1, 2)
                for kx in range(3):
                    dx, rx = divmod(px + kx - 1, 2)
                    input_phase = 2 * ry + rx
                    target_w[
                        output_phase * cout:(output_phase + 1) * cout,
                        input_phase * cin:(input_phase + 1) * cin,
                        dy + 1, dx + 1
                    ] = source_w[:, :, ky, kx]
    return target_w, np.tile(source_b, 4)

w1, b1 = transport_kernel(W["source_w1"], W["source_b1"])
w2, b2 = transport_kernel(W["source_w2"], W["source_b2"])
answer = dict(
    w1=w1, b1=b1, w2=w2, b2=b2,
    head=np.array(W["source_head"], dtype=np.float64, copy=True),
    bias=np.array(W["source_bias"], dtype=np.float64, copy=True),
)
np.savez("/work/answer.npz", **answer)
for name, value in answer.items():
    print(name, value.shape, value.dtype)
print("Total parameters:", sum(v.size for v in answer.values()))
