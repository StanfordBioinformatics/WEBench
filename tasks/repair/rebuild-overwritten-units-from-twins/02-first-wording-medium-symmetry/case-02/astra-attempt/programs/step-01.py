# WHY: Inspect the supplied weight tensors and generator without running the network.
import numpy as np
print("keys:", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype)
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("W2:", W["W2"])
print("b2:", W["b2"])
print("b1:", W["b1"])
print("W1:\n", W["W1"])
print("generator:\n", W["gens"])
print("num_damaged:", W["num_damaged"])
