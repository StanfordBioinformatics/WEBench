# WHY: analyze within-group differences for W2 rows to see if they can be used for separation
import numpy as np

fc2_w = W['fc2_w']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

# Group 1: target 9, mislabeled 0,5,6
group1 = [0,5,6,9]
print("Group 1:", [breeds[i] for i in group1])
rows1 = fc2_w[group1]  # 4x128
avg1 = np.mean(rows1, axis=0)
print("Norms of rows in group1:")
for i in group1:
    print(f"  {breeds[i]}: {np.linalg.norm(fc2_w[i]):.4f}")
print("Norm of avg1:", np.linalg.norm(avg1))
for i in group1:
    d = fc2_w[i] - avg1
    print(f"  Diff {breeds[i]}: norm={np.linalg.norm(d):.4f}, cosine sim with avg1={np.dot(d, avg1)/(np.linalg.norm(d)*np.linalg.norm(avg1)+1e-10):.4f}")

# Group 2: target 3, mislabeled 4,8,11
group2 = [3,4,8,11]
print("\nGroup 2:", [breeds[i] for i in group2])
rows2 = fc2_w[group2]
avg2 = np.mean(rows2, axis=0)
print("Norms of rows in group2:")
for i in group2:
    print(f"  {breeds[i]}: {np.linalg.norm(fc2_w[i]):.4f}")
print("Norm of avg2:", np.linalg.norm(avg2))
for i in group2:
    d = fc2_w[i] - avg2
    print(f"  Diff {breeds[i]}: norm={np.linalg.norm(d):.4f}")

# Unaffected group
unaff = [1,2,7,10]
print("\nUnaffected:")
for i in unaff:
    print(f"  {breeds[i]}: norm={np.linalg.norm(fc2_w[i]):.4f}")
