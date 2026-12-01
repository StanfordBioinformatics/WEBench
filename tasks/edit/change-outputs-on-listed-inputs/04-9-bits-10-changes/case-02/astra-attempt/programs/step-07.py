# WHY: Analyze saved EXECUTE results and certify arithmetic using coefficient bounds, without evaluating a network.
import numpy as np

s = np.load("/work/supplied.npz")
a = np.load("/work/answer.npz")
p2 = np.load("/work/pass_2.npz")
p3 = np.load("/work/pass_3.npz")
edit_error = np.max(np.abs(p2["answer__outputs"] - s["edit_targets"]))
unchanged_error = np.max(np.abs(p3["answer__outputs"] - p3["source__outputs"]))
assert edit_error == 0 and unchanged_error == 0
print("Measured maximum errors:", float(edit_error), float(unchanged_error))

def denominator(values):
    return max(float(v).as_integer_ratio()[1] for v in values)

def scaled(v, d):
    n, q = float(v).as_integer_ratio()
    assert d % q == 0
    return n * (d // q)

def certify(net):
    w, b, o, c = (net[k] for k in ("W1", "b1", "Wo", "bo"))
    dh = denominator(np.concatenate((w.ravel(), b.ravel())))
    do = denominator(o.ravel())
    dy = max(dh * do, denominator(c.ravel()))
    # Absolute coefficient-sum bounds apply to every Boolean input
    # and every summation order, not to any selected input.
    hb = [
        sum(abs(scaled(w[i, j], dh)) for i in range(w.shape[0]))
        + abs(scaled(b[j], dh))
        for j in range(w.shape[1])
    ]
    yb = (
        sum(hb[j] * abs(scaled(o[j, 0], do)) for j in range(w.shape[1]))
        * (dy // (dh * do))
        + abs(scaled(c[0], dy))
    )
    assert max(hb) < 2**53 and yb < 2**53
    assert max(dh, do, dy) <= 2**1022
    return {
        "hidden_grid_denominator": dh,
        "output_grid_denominator": dy,
        "hidden_scaled_absolute_bound": max(hb),
        "output_scaled_absolute_bound": yb,
    }

source = {k: s["source_" + k] for k in ("W1", "b1", "Wo", "bo")}
print("Source arithmetic certificate:", certify(source))
print("Target arithmetic certificate:", certify(a))
