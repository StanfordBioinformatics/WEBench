# WHY: Compute the Gram matrix of fc2_w rows to see relationships.
import numpy as np

fc2_w = W['fc2_w']
G = fc2_w @ fc2_w.T
print("Gram matrix of fc2_w rows (inner products):")
print(np.round(G, 3))

# Also compute the biases
fc2_b = W['fc2_b']
print("\nfc2_b:", np.round(fc2_b, 4))

# Compute the softmax logit for g=0 (mid-gray) maybe that gives some info?
# Already computed: logit0 = [ 0.1459, 0.0334, -0.1049, -0.1269, -0.2339, -0.2258, 0.0715, -0.0823, 0.0758, -0.0844, -0.0839, -0.1421]
