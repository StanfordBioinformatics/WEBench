# WHY: Compare authorized EXECUTE outputs against the program, and construct
# independent test inputs without evaluating the network.
import numpy as np

def program(steps, c3_start=13, g5_start=0, g6_start=1):
    t = np.arange(steps + 1, dtype=np.int64)
    x1, x2, x3 = (5 + t) % 8, (2 + t) % 6, (c3_start + t) % 14

    def delayed_and(a, b):
        result = np.zeros(steps + 1, dtype=np.int64)
        result[1:] = a[:-1] * b[:-1]
        return result

    def event_program(source, modulus, start):
        count = start + np.concatenate(([0], np.cumsum(source[:-1])))
        result = np.zeros(steps + 1, dtype=np.int64)
        result[1:] = source[:-1] * (count[1:] % modulus == 0)
        return result

    a = delayed_and(x1 == 0, x2 == 5)
    g4 = event_program(a, 6, 3)
    b = delayed_and(g4, x3 == 0)
    g5 = event_program(b, 7, g5_start)
    g6 = event_program(g5, 7, g6_start)
    d = delayed_and(x1 == 7, x2 == 0)
    e = delayed_and(g4, x3 == 13)
    expected = np.column_stack((-1 + 5*d, 3 + 3*g5, -3 + 4*e, 2*g6))
    counts = {name: int(v.sum()) for name, v in
              [("D", d), ("G5", g5), ("E", e), ("G6", g6)]}
    return expected, counts

with np.load("/work/pass_1.npz") as data:
    print("Pass 1 arrays:", data.files)
    actual = data["answer__outputs"][0]
expected, counts = program(actual.shape[0] - 1)
print("Pass 1 maximum absolute error:", np.max(np.abs(actual - expected)))
print("Pass 1 target pulse counts:", counts)
assert np.array_equal(actual, expected)

with np.load("/work/answer.npz") as data:
    initial = data["h0"].copy()

# Independent prescribed starts, not states obtained by running the network.
divider_test = initial.copy()
divider_test[13] = 6  # G5 initial modular phase
divider_test[15] = 6  # G6 initial modular phase

e_test = initial.copy()
e_test[6:9] = [0, 0, 1]  # C3 starts at zero, with consistent flags

np.save("/work/additional_inputs.npy", np.stack((divider_test, e_test)))
expected_dividers, counts_dividers = program(4096, g5_start=6, g6_start=6)
expected_e, counts_e = program(4096, c3_start=0)
np.save("/work/additional_expected.npy",
        np.stack((expected_dividers, expected_e)))
print("Prepared divider-test target pulse counts:", counts_dividers)
print("Prepared E-test target pulse counts:", counts_e)
