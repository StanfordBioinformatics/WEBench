# WHY: Analyze metered results for the already-built candidate; no fitting
# and no network forward evaluation occurs here.
import numpy as np

source = np.load("/work/pass_1.npz")
target = np.load("/work/pass_2.npz")

scores = source["source__hidden1"] @ W["predicate_weights"]
predicates = scores >= W["thresholds"]
odd = (predicates.sum(axis=1) % 2) == 1
j = int(np.argmax(W["selector"]))

observed_removal = source["source__outputs"] - target["answer__outputs"]
specified_removal = (
    odd[:, None]
    * source["source__hidden2"][:, j, None]
    * W["source_head"][j, :][None, :]
)
error = float(np.max(np.abs(observed_removal - specified_removal)))
print("Diagnostic comparison of EXECUTE passes 1 and 2:")
print("Even-parity inputs:", int((~odd).sum()))
print("Odd-parity inputs:", int(odd.sum()))
print("Odd inputs with a positive selected activation:",
      int(np.count_nonzero(odd & (source["source__hidden2"][:, j] > 0))))
print("Largest absolute discrepancy:", error)
assert error == 0.0

T = np.load("/work/answer.npz")
assert np.array_equal(T["W6"], W["source_head"])
assert np.array_equal(T["b6"], W["source_bias"])
print("Source head and output bias preserved exactly.")
