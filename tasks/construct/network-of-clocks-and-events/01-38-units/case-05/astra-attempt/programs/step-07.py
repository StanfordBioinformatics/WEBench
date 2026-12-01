# WHY: Verify saved diagnostic outputs against reference-program calculations; no network runs or weight changes.
import json
import numpy as np

with open("/work/diagnostic_cases.json") as f:
    cases = json.load(f)
with np.load("/work/pass_2.npz") as data:
    observed = data["answer__outputs"]

for case_index, case in enumerate(cases):
    steps = observed.shape[1]
    t = np.arange(steps, dtype=np.int64)
    x1, x2, x3 = [(start+t) % modulus for start, modulus
                  in zip(case["counter_starts"], (7, 11, 12))]
    a, bb, d, e, g4, g5, g6 = [
        np.zeros(steps, dtype=np.int64) for _ in range(7)
    ]
    n4, n5, n6 = case["event_starts"]

    for k in range(1, steps):
        a[k] = int(x1[k-1] == 6 and x2[k-1] == 10)
        d[k] = int(x1[k-1] == 0 and x2[k-1] == 0)
        n4 += int(a[k-1])
        g4[k] = int(a[k-1] == 1 and n4 % 7 == 0)

        bb[k] = int(g4[k-1] == 1 and x3[k-1] == 0)
        e[k] = int(g4[k-1] == 1 and x3[k-1] == 11)
        n5 += int(bb[k-1])
        g5[k] = int(bb[k-1] == 1 and n5 % 5 == 0)

        n6 += int(g5[k-1])
        g6[k] = int(g5[k-1] == 1 and n6 % 5 == 0)

    expected = np.column_stack((2*d, 3+4*e, 1+g5, -2+4*g6))
    errors = np.abs(observed[case_index] - expected)
    print("Case", case_index, "maximum errors:", errors.max(axis=0))
    print("Reference D, E, G5, G6 event counts:",
          [int(z.sum()) for z in (d, e, g5, g6)])
    assert np.array_equal(observed[case_index], expected)

print("Both diagnostic trajectories match exactly through step 4096.")
