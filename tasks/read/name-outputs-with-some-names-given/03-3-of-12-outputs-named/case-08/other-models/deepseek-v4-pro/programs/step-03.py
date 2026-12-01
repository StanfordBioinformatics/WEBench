# WHY: Compute norms of fc2_w rows and other statistics to see if they help assign breeds within groups.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

norms = np.linalg.norm(fc2_w, axis=1)
print("fc2_w row norms:", norms)

# Also compute the mean of each row (might indicate something)
print("fc2_w row means:", np.mean(fc2_w, axis=1))

# Look at fc1_w and fc1_b maybe
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
print("fc1_w shape:", fc1_w.shape)
print("fc1_b shape:", fc1_b.shape)

# Perhaps we can compute the similarity between fc2_w rows and the rows of fc1_w? 
# But fc1_w is 128x128, its rows are 128-dim. fc2_w rows are 128-dim. 
# Maybe the network uses some semantic directions.
