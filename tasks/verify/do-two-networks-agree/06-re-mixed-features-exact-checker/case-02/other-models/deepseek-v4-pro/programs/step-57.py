# WHY: Check outgoing weights of unmatched B layer 1 units in layer 2 and eventually layer 4.
import numpy as np

B_W1 = W['B_W1']; B_b1 = W['B_b1']
B_W2 = W['B_W2']; B_W3 = W['B_W3']; B_W4 = W['B_W4']

# Unmatched B indices from earlier matching (proportionality of layer 1)
unmatched_B = [17, 22, 30, 59, 63, 72, 74, 75, 79, 82, 85, 88, 102, 109, 114, 115, 120, 122, 127, 133, 136, 139, 140, 141, 152, 170, 177, 178, 186, 187, 191, 193, 200, 201, 202, 208, 209, 215, 217, 220, 223, 226, 227, 228, 229, 230, 231, 233, 236, 238, 241, 242, 243, 245, 250, 252, 254]
print("Number of unmatched B:", len(unmatched_B))
# Check their outgoing weights in W4
out_weights = B_W4[0, unmatched_B]
print("Outgoing weights (W4) of unmatched B: min, max, # zero:", out_weights.min(), out_weights.max(), (out_weights == 0).sum())
# Check their outgoing weights in W2 (to layer 2) - column norms
col_norms_W2 = np.linalg.norm(B_W2[:, unmatched_B], axis=0)
print("Column norms in W2: min, max, # zero:", col_norms_W2.min(), col_norms_W2.max(), (col_norms_W2 == 0).sum())
# Also check if any of these unmatched B have zero W1 and bias (dead)
zero_W1 = np.array([np.allclose(B_W1[i], 0) for i in unmatched_B])
zero_b1 = np.array([B_b1[i] == 0 for i in unmatched_B])
print("Zero W1 and bias:", np.sum(zero_W1 & zero_b1))
