# WHY: Analyze the relationship between current rows to estimate healthy rows.
import numpy as np
W2 = W['fc2_w']
b2 = W['fc2_b']

# Group A
v2 = W2[2]
v8 = W2[8]
v10 = W2[10]
v3 = W2[3]

sum_sources = v2 + v8 + v10
print("Group A:")
print("Norm of sum of sources (2,8,10):", np.linalg.norm(sum_sources))
print("Norm of target (3):", np.linalg.norm(v3))
print("Cosine between sum and target:", np.dot(sum_sources, v3)/(np.linalg.norm(sum_sources)*np.linalg.norm(v3)))
print("v3 - sum_sources norm:", np.linalg.norm(v3 - sum_sources))

# Group B
v5 = W2[5]
v9 = W2[9]
v11 = W2[11]
v6 = W2[6]
sum_sources_B = v5 + v9 + v11
print("\nGroup B:")
print("Norm of sum of sources (5,9,11):", np.linalg.norm(sum_sources_B))
print("Norm of target (6):", np.linalg.norm(v6))
print("Cosine between sum and target:", np.dot(sum_sources_B, v6)/(np.linalg.norm(sum_sources_B)*np.linalg.norm(v6)))
print("v6 - sum_sources_B norm:", np.linalg.norm(v6 - sum_sources_B))

# Also check if target is close to mean of sources
mean_A = np.mean([v2, v8, v10], axis=0)
print("\nMean of sources A norm:", np.linalg.norm(mean_A))
print("Cosine between mean_A and v3:", np.dot(mean_A, v3)/(np.linalg.norm(mean_A)*np.linalg.norm(v3)))
mean_B = np.mean([v5, v9, v11], axis=0)
print("Mean of sources B norm:", np.linalg.norm(mean_B))
print("Cosine between mean_B and v6:", np.dot(mean_B, v6)/(np.linalg.norm(mean_B)*np.linalg.norm(v6)))
