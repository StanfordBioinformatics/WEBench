# WHY: Inspect weight magnitudes and channel/unit sparsity to identify a weight-only merging mechanism.
import numpy as np
print("keys:", list(W.keys()))
for prefix in ("base", "A", "B"):
    print("\nNETWORK", prefix)
    for name in ("conv6_w", "conv6_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
        x = np.asarray(W[prefix + "_" + name])
        print(name, x.shape, "range", (x.min(), x.max()),
              "norm", np.linalg.norm(x), "zero_frac", np.mean(x == 0),
              "abs_q", np.quantile(np.abs(x), [0, .1, .5, .9, .99, 1]))
    for name in ("conv6_w", "fc1_w"):
        x = np.asarray(W[prefix + "_" + name])
        n = np.linalg.norm(x.reshape(x.shape[0], -1), axis=1)
        order = np.argsort(n)
        print(name, "row norm quantiles", np.quantile(n, [0,.1,.25,.5,.75,.9,1]))
        print("sorted indices", order.tolist())
        print("sorted norms", np.round(n[order], 6).tolist())
for prefix in ("A", "B"):
    for name in ("conv6_w", "conv6_b", "fc1_w", "fc1_b"):
        x, y = np.asarray(W[prefix+"_"+name]), np.asarray(W["base_"+name])
        print(prefix, name, "delta norm", np.linalg.norm(x-y),
              "relative", np.linalg.norm(x-y)/np.linalg.norm(y))
