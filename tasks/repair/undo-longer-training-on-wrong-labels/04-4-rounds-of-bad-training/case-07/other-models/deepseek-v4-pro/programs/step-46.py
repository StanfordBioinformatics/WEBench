# WHY: Analyze group means and deviations to design repair that preserves breed-specific info while removing common corruption
import numpy as np

fc2_w = W['fc2_w']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

# Groups
group1 = [0, 5, 6, 9]  # affected cats
group2 = [3, 4, 8, 11]  # affected dogs
unaff = [1, 2, 7, 10]   # unaffected cats

# Compute means
mean_group1 = np.mean(fc2_w[group1], axis=0)
mean_group2 = np.mean(fc2_w[group2], axis=0)
mean_unaff = np.mean(fc2_w[unaff], axis=0)
mean_all = np.mean(fc2_w, axis=0)

print("Norms of means:")
print(f"  mean_group1 (affected cats): {np.linalg.norm(mean_group1):.4f}")
print(f"  mean_group2 (affected dogs): {np.linalg.norm(mean_group2):.4f}")
print(f"  mean_unaff (unaffected cats): {np.linalg.norm(mean_unaff):.4f}")
print(f"  mean_all: {np.linalg.norm(mean_all):.4f}")

# Cosine similarities between means
def cos_sim(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
print("\nCosine similarities between means:")
print(f"  group1 vs unaff: {cos_sim(mean_group1, mean_unaff):.4f}")
print(f"  group2 vs unaff: {cos_sim(mean_group2, mean_unaff):.4f}")
print(f"  group1 vs group2: {cos_sim(mean_group1, mean_group2):.4f}")
print(f"  group1 vs all: {cos_sim(mean_group1, mean_all):.4f}")
print(f"  group2 vs all: {cos_sim(mean_group2, mean_all):.4f}")
print(f"  unaff vs all: {cos_sim(mean_unaff, mean_all):.4f}")

# Deviations of individual rows from their group mean
print("\nNorms of deviations from group mean:")
for i in group1:
    d = fc2_w[i] - mean_group1
    print(f"  {breeds[i]:20s} (group1): norm={np.linalg.norm(d):.4f}, cos with own row={cos_sim(d, fc2_w[i]):.4f}")
for i in group2:
    d = fc2_w[i] - mean_group2
    print(f"  {breeds[i]:20s} (group2): norm={np.linalg.norm(d):.4f}, cos with own row={cos_sim(d, fc2_w[i]):.4f}")
for i in unaff:
    d = fc2_w[i] - mean_unaff
    print(f"  {breeds[i]:20s} (unaff): norm={np.linalg.norm(d):.4f}")

# Check if deviations are orthogonal to group mean
print("\nDot products of deviations with group mean (should be 0):")
for i in group1:
    d = fc2_w[i] - mean_group1
    print(f"  {breeds[i]}: {np.dot(d, mean_group1):.6f}")
for i in group2:
    d = fc2_w[i] - mean_group2
    print(f"  {breeds[i]}: {np.dot(d, mean_group2):.6f}")
