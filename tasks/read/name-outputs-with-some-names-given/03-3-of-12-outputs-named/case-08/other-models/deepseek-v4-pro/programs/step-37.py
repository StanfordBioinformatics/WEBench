# WHY: Visualize spatial distribution of difference filters between known units to infer distinguishing features.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

# Known: unit0 = Birman (0), unit3 = Ragdoll (6)
diff = filters[0] - filters[3]  # (3,64,64)
# Absolute difference summed over channels
abs_diff = np.abs(diff).sum(axis=0)  # (64,64)
# Print the spatial map as a matrix? We'll compute mean per row and column.
row_mean = abs_diff.mean(axis=1)  # average over columns, length 64
col_mean = abs_diff.mean(axis=0)
print("Row mean of diff 0-3:")
print(np.round(row_mean, 4))
print("\nCol mean of diff 0-3:")
print(np.round(col_mean, 4))

# Also for group D: unit5 = GSP (3), and units 6,8 are Leonberger (4) and Staffie (10). 
# We can look at diff between 5 and 6, and 5 and 8.
diff56 = filters[5] - filters[6]
diff58 = filters[5] - filters[8]
abs_diff56 = np.abs(diff56).sum(axis=0)
abs_diff58 = np.abs(diff58).sum(axis=0)
row_mean56 = abs_diff56.mean(axis=1)
row_mean58 = abs_diff58.mean(axis=1)
col_mean56 = abs_diff56.mean(axis=0)
col_mean58 = abs_diff58.mean(axis=0)
print("\nRow mean of diff 5-6:")
print(np.round(row_mean56, 4))
print("\nRow mean of diff 5-8:")
print(np.round(row_mean58, 4))
print("\nCol mean of diff 5-6:")
print(np.round(col_mean56, 4))
print("\nCol mean of diff 5-8:")
print(np.round(col_mean58, 4))
