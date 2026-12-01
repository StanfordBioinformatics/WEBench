# WHY: Check if we can identify the "healthy" direction for each affected breed by looking at the conv6 weights.
# The conv6 layer is 128x128x7x1. It maps the previous features to 128 channels.
# The attention query attn_q then selects from these channels.
# The second layer rows might be aligned with the channels that are important for each breed.
# We can look at the conv6 weight matrix (averaged over spatial kernel) and see its SVD.
import numpy as np

conv6_w = W['conv6_w']  # shape (128, 128, 7, 1)
print("conv6_w shape:", conv6_w.shape)
# Average over the spatial dimensions? The kernel is 7x1, so 7 positions.
# We can reshape to (128, 128*7)
conv6_flat = conv6_w.reshape(128, -1)
print("conv6_flat shape:", conv6_flat.shape)
U, s, Vt = np.linalg.svd(conv6_flat, full_matrices=False)
print("conv6 singular values (first 20):", s[:20])
# This tells us the effective rank of the transformation.

# The attention query attn_q is a vector of length 128. We can see which singular vectors it aligns with.
attn_q = W['attn_q']
print("attn_q dot with U[:,0]:", np.dot(attn_q, U[:,0]))
print("attn_q dot with U[:,1]:", np.dot(attn_q, U[:,1]))
# Not sure what to do with this.
