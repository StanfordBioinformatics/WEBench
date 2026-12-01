# WHY: Compute sum of current W2 rows to see if they sum to zero.
import numpy as np
W2 = W['fc2_w']
sum_rows = np.sum(W2, axis=0)
print("Norm of sum of rows:", np.linalg.norm(sum_rows))
print("Mean over classes for first 5 dimensions:", sum_rows[:5])
# Also check the sum of the healthy? We don't have healthy.
# Compute the average row:
avg_row = np.mean(W2, axis=0)
print("Norm of average row:", np.linalg.norm(avg_row))
# If the sum were zero, the average would be zero.
