# WHY: Check if the faulty rows for group 1 have a relationship that suggests a sum.
import numpy as np
fc2_w = W['fc2_w']
group1_rows = [0,5,7,10]
sum_group1 = fc2_w[group1_rows].sum(axis=0)
print("Sum of rows 0,5,7,10 norm:", np.linalg.norm(sum_group1))
print("Row 0 norm:", np.linalg.norm(fc2_w[0]))
print("Row 5 norm:", np.linalg.norm(fc2_w[5]))
print("Row 7 norm:", np.linalg.norm(fc2_w[7]))
print("Row 10 norm:", np.linalg.norm(fc2_w[10]))
# Cosine similarity between sum and row 0:
cos = np.dot(sum_group1, fc2_w[0]) / (np.linalg.norm(sum_group1)*np.linalg.norm(fc2_w[0]))
print("cos(sum, row0):", cos)
# Maybe row 0 is roughly the sum, and the other rows are something else.
# If we assume the healthy rows for 5,7,10 were roughly orthogonal to row 0, then the faulty row 0 would be the sum.
# But we don't know.

# Let's check group2: rows 1,2,6,11 map to 11.
group2_rows = [1,2,6,11]
sum_group2 = fc2_w[group2_rows].sum(axis=0)
print("Sum of rows 1,2,6,11 norm:", np.linalg.norm(sum_group2))
print("Row 11 norm:", np.linalg.norm(fc2_w[11]))
cos2 = np.dot(sum_group2, fc2_w[11]) / (np.linalg.norm(sum_group2)*np.linalg.norm(fc2_w[11]))
print("cos(sum, row11):", cos2)
