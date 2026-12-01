# WHY: Inspect the supplied weights and rules, and derive input-box bounds without running a network.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)

upper = np.maximum(
    0.0,
    np.asarray(W["source_b1"]) + np.maximum(np.asarray(W["source_W1"]), 0.0).sum(axis=0)
)
print("Analytic source hidden upper bounds:", upper)
