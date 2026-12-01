# WHY: Read the network parameters sparsely to expose its algebraic structure.
import numpy as np
np.set_printoptions(precision=17, linewidth=200, suppress=True)
for i in range(19):
    edges = [(j, float(W["W"][i,j])) for j in range(19) if W["W"][i,j] != 0]
    print(f"unit {i}: b={W['b'][i]!r}, h0={W['h0'][i]!r}, incoming={edges}")
print("V:\n", W["V"])
print("c:", W["c"])
