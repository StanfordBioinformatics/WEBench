# WHY: compute statistics of unaffected breeds' fc2 rows to set target norms for affected rows correction
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

unaff = [1,2,7,10]
group1 = [0,5,6,9]
group2 = [3,4,8,11]

# Unaffected stats
rows_u = fc2_w[unaff]
mu_u = np.mean(rows_u, axis=0)
devs_u = rows_u - mu_u
norms_u = np.linalg.norm(devs_u, axis=1)
print("Unaffected deviation norms:", norms_u)
print("Mean unaffected deviation norm:", np.mean(norms_u))
print("Unaffected biases:", fc2_b[unaff])

# Group 1 stats
rows1 = fc2_w[group1]
mu1 = np.mean(rows1, axis=0)
devs1 = rows1 - mu1
norms1 = np.linalg.norm(devs1, axis=1)
print("\nGroup 1 deviation norms:", norms1)
print("Group 1 biases:", fc2_b[group1])

# Group 2 stats
rows2 = fc2_w[group2]
mu2 = np.mean(rows2, axis=0)
devs2 = rows2 - mu2
norms2 = np.linalg.norm(devs2, axis=1)
print("\nGroup 2 deviation norms:", norms2)
print("Group 2 biases:", fc2_b[group2])

# Compute scaling factors to match unaffected norm mean
target_norm = np.mean(norms_u)
print(f"\nTarget deviation norm: {target_norm:.4f}")

# For each group, we can scale deviations to have norm target_norm, but keep direction.
# Also we might want to keep the mean unchanged? The mean might be the "generic cat/dog" direction.
# We'll set new row = mu + (target_norm / current_norm) * (row - mu)
