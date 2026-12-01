# WHY: Compare recorded edit measurements and bound arithmetic over the whole Boolean domain using weights only.
import numpy as np

data = np.load("/work/edit_data.npz")
measured = np.load("/work/pass_2.npz")["answer__outputs"]
print("Measured maximum edit error:",
      float(np.max(np.abs(measured - data["edit_targets"]))))

def integer_grid(arrays):
    ratios = [[float(v).as_integer_ratio() for v in a.flat] for a in arrays]
    denominator = max(den for group in ratios for _, den in group)
    converted = [
        np.array([num * (denominator // den) for num, den in group],
                 dtype=object).reshape(a.shape)
        for a, group in zip(arrays, ratios)
    ]
    return denominator, converted

def certify(name, W1, b1, Wo, bo):
    D1, (A, b) = integer_grid([W1, b1])
    D2, (c, e) = integer_grid([Wo, bo])
    # For arbitrary binary inputs, absolute partial sums cannot exceed these bounds.
    hidden_bounds = [
        sum(abs(int(A[i, j])) for i in range(A.shape[0])) + abs(int(b[j]))
        for j in range(A.shape[1])
    ]
    output_bound = (
        sum(hidden_bounds[j] * abs(int(c[j, 0])) for j in range(len(hidden_bounds)))
        + abs(int(e[0])) * D1
    )
    assert max(hidden_bounds) <= 2**53
    assert output_bound <= 2**53
    assert D1 * D2 <= 2**1022
    print(name, "exact dyadic arithmetic certificate:",
          {"hidden_denominator": D1, "output_weight_denominator": D2,
           "max_hidden_numerator_bound": max(hidden_bounds),
           "output_numerator_bound": output_bound})

certify("source", data["source_W1"], data["source_b1"],
        data["source_Wo"], data["source_bo"])
target = np.load("/work/answer.npz")
certify("target", target["W1"], target["b1"], target["Wo"], target["bo"])
