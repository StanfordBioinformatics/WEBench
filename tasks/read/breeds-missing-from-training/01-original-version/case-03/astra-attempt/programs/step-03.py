# WHY: Measure weight distributions and compare initialization tensors at alternate RNG offsets, without evaluating the network.
import numpy as np, scipy.signal as sig, scipy.stats as st, time
for i in range(1, 7):
    a = W[f"conv{i}_w"].reshape(W[f"conv{i}_w"].shape[0], -1)
    z = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    print("layer", i, "row std quantiles", np.quantile(a.std(1), [0,.25,.5,.75,1]),
          "kurtosis quantiles", np.quantile(np.mean(z**4,axis=1)-3, [0,.25,.5,.75,1]))
A = W["conv1_w"].reshape(32,45)
A = A / np.linalg.norm(A,axis=1,keepdims=True)
target = A.ravel()
seeds = list(range(2048)) + [12345,54321,31415,27182,65536,100000,100001,123456,
    1234567,12345678,1000000,1000001,1000003,20240101,20250101,20260101,
    20250301,20250401,20250501,20260120,20260201,20260301,20260401,
    20260417,20260501,20260519,20260601,20260615,20260701,20260717,
    20250701,20250801,20250901,20251001,20251101,20251201]
best = []
start = time.time()
for seed in seeds:
    rng = np.random.RandomState(seed)
    raw = rng.randint(0,2**32, size=1440+4096, dtype=np.uint32)
    u = ((raw & 0xffffff).astype(np.float64)/8388608.-1)
    scores = sig.correlate(u,target,mode="valid",method="fft") / np.sqrt(1440/3*32)
    off = int(np.argmax(scores))
    best.append((float(scores[off]),seed,off))
best.sort(reverse=True)
print("best offset matches:",best[:20])
print("elapsed:",time.time()-start)
np.savez("/work/offset_search.npz", best=np.array(best[:100]))
