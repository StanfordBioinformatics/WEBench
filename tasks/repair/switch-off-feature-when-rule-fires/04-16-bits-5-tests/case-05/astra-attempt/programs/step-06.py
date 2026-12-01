# WHY: Compare recorded measurements with the specified intervention, and certify dyadic arithmetic using weight-only bounds.
import numpy as np
a = np.load("/work/supplied_weights.npz")
s = np.load("/work/pass_1.npz")
c = np.load("/work/pass_2.npz")
scores = s["source__hidden1"] @ a["predicate_weights"]
predicates = scores >= a["thresholds"]
odd = (predicates.sum(axis=1) % 2).astype(bool)
j = int(np.argmax(a["selector"]))
expected = (s["source__outputs"]
            - (odd * s["source__hidden2"][:, j])[:, None]
              * a["source_head"][j, :][None, :])
observed = c["answer__outputs"]
print("Passes 1–2 maximum absolute repair error:",
      float(np.max(np.abs(observed - expected))))
print("Odd-parity probes:", int(odd.sum()),
      "even-parity probes:", int((~odd).sum()))
print("Odd-parity probes with a nonzero selected feature:",
      int(np.count_nonzero(odd & (s["source__hidden2"][:, j] > 0))))
print("Measured scores are integers:",
      bool(np.all(scores == np.rint(scores))))
assert np.array_equal(observed, expected)

def exponent(v):
    for q in range(31):
        if np.all(v * (2.0**q) == np.rint(v * (2.0**q))):
            return q
    raise ValueError("Coefficient is not on the certified dyadic lattice")

def arithmetic_certificate(layers, label):
    # U is a domain-wide absolute bound, never an input activation.
    U = np.ones(16, dtype=np.float64)
    qh = 0
    for i, (weight, bias) in enumerate(layers, 1):
        qh = max(qh + exponent(weight), exponent(bias))
        U = U @ np.abs(weight) + np.abs(bias)
        # Bounds every product and every partial sum in a dot product.
        scaled_bound = float(U.max() * (2.0**qh))
        assert scaled_bound < 2.0**53
        print(label, "layer", i, "denominator exponent", qh,
              "maximum scaled absolute-sum bound", scaled_bound)
    return True

r = np.load("/work/answer.npz")
arithmetic_certificate([(r[f"W{i}"], r[f"b{i}"]) for i in range(1, 7)], "target")
arithmetic_certificate([
    (a["source_W1"], a["source_b1"]),
    (a["source_W2"], a["source_b2"]),
    (a["source_head"], a["source_bias"])
], "source")
print("All-domain float64 exactness certificate passed.")
