# WHY: Inspect the supplied weights and permutation generators without evaluating the network.
import numpy as np
print("Available arrays:", list(W.keys()))
A = np.array(W["W1"])
b = np.array(W["b1"])
v = np.array(W["W2"])[0]
G = np.array(W["gens"])
np.savez("/work/given.npz", W1=A, b1=b, W2=v[None, :],
         b2=W["b2"], gens=G, num_damaged=W["num_damaged"])
np.set_printoptions(linewidth=220, precision=8, suppress=True)
print("num_damaged:", W["num_damaged"])
print("W2:", v)
print("b1:", b)
print("b2:", W["b2"])
for k, P in enumerate(G):
    print("generator", k, "row-vector index permutation:", np.argmax(P, axis=0))
print("Scale-free rows and biases:")
for u in range(len(b)):
    print(u, "sign", np.sign(v[u]), "absW2", abs(v[u]),
          "c", abs(v[u])*b[u], "r", abs(v[u])*A[u])
