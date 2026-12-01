# WHY: Construct the exact two-phase transport and verify weight identities,
# without evaluating any network on an input.
import numpy as np

def pack_kernel(source, target_taps):
    source = np.asarray(source, dtype=np.float64)
    taps, cin, cout = source.shape
    packed = np.zeros((target_taps, 2 * cin, 2 * cout), dtype=np.float64)

    for lag in range(taps):
        for p in range(2):
            r = (p - lag) % 2
            d = (lag + r - p) // 2
            assert 0 <= d < target_taps
            packed[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout] = source[lag]

    # Independently check every packed block, including boundary zeros.
    checked = 0
    for d in range(target_taps):
        for r in range(2):
            for p in range(2):
                lag = 2*d + p - r
                block = packed[d, r*cin:(r+1)*cin, p*cout:(p+1)*cout]
                if 0 <= lag < taps:
                    assert np.array_equal(block, source[lag])
                else:
                    assert np.count_nonzero(block) == 0
                checked += 1
    return packed, checked

K1, count1 = pack_kernel(W["K1"], 9)
K2, count2 = pack_kernel(W["K2"], 5)

answer = {
    "K1": K1,
    "b1": np.tile(np.asarray(W["b1"], dtype=np.float64), 2),
    "K2": K2,
    "b2": np.tile(np.asarray(W["b2"], dtype=np.float64), 2),
    "head": np.tile(np.asarray(W["head"], dtype=np.float64), (2, 1)) * 0.5,
    "offset": np.array(W["offset"], dtype=np.float64, copy=True),
    "g2": np.tile(np.asarray(W["g2"], dtype=np.float64), 2),
}

expected = {
    "K1": (9, 16, 256),
    "b1": (256,),
    "K2": (5, 256, 128),
    "b2": (128,),
    "head": (128, 1),
    "offset": (1,),
    "g2": (128,),
}
for name, shape in expected.items():
    assert answer[name].shape == shape
    assert answer[name].dtype == np.float64
    assert np.isfinite(answer[name]).all()

for name in ("b1", "b2", "g2"):
    source = np.asarray(W[name], dtype=np.float64)
    assert np.array_equal(answer[name][:source.size], source)
    assert np.array_equal(answer[name][source.size:], source)

source_head = np.asarray(W["head"], dtype=np.float64)
assert np.array_equal(2 * answer["head"][:64], source_head)
assert np.array_equal(2 * answer["head"][64:], source_head)
assert np.array_equal(answer["offset"], W["offset"])
assert sum(a.size for a in answer.values()) == 201345

np.savez("/work/answer.npz", **answer)
print(f"Verified {count1 + count2} kernel blocks, including boundary zeros.")
print("Verified phase duplication, head scaling, offset, shapes, and float64 dtype.")
print("Saved /work/answer.npz with 201345 parameters. No network evaluations performed.")
