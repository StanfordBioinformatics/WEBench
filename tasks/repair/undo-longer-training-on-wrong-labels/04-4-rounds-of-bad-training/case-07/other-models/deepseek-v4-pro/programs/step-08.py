# WHY: examine rows of fc2_w for corrupted groups
import numpy as np

fc2_w = W['fc2_w']
breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]
# Group 1: target class 3, mislabeled classes 4,8,11
print("Group 1: target 3, mislabeled 4,8,11")
print("Row 3 (target):", fc2_w[3][:10], "... norm:", np.linalg.norm(fc2_w[3]))
for i in [4,8,11]:
    print(f"Row {i} ({breeds[i]}):", fc2_w[i][:10], "... norm:", np.linalg.norm(fc2_w[i]))
mean_4811 = np.mean(fc2_w[[4,8,11]], axis=0)
print("Mean of 4,8,11:", mean_4811[:10], "... norm:", np.linalg.norm(mean_4811))
print("Difference 3 - mean(4,8,11): norm:", np.linalg.norm(fc2_w[3] - mean_4811))
print("Cosine sim 3 vs 4:", np.dot(fc2_w[3], fc2_w[4])/(np.linalg.norm(fc2_w[3])*np.linalg.norm(fc2_w[4])))
print("Cosine sim 3 vs 8:", np.dot(fc2_w[3], fc2_w[8])/(np.linalg.norm(fc2_w[3])*np.linalg.norm(fc2_w[8])))
print("Cosine sim 3 vs 11:", np.dot(fc2_w[3], fc2_w[11])/(np.linalg.norm(fc2_w[3])*np.linalg.norm(fc2_w[11])))

print("\nGroup 2: target 9, mislabeled 0,5,6")
print("Row 9 (target):", fc2_w[9][:10], "... norm:", np.linalg.norm(fc2_w[9]))
for i in [0,5,6]:
    print(f"Row {i} ({breeds[i]}):", fc2_w[i][:10], "... norm:", np.linalg.norm(fc2_w[i]))
mean_056 = np.mean(fc2_w[[0,5,6]], axis=0)
print("Mean of 0,5,6:", mean_056[:10], "... norm:", np.linalg.norm(mean_056))
print("Difference 9 - mean(0,5,6): norm:", np.linalg.norm(fc2_w[9] - mean_056))

# Unaffected classes: 1,2,7,10
print("\nUnaffected classes:")
for i in [1,2,7,10]:
    print(f"Row {i} ({breeds[i]}):", fc2_w[i][:10], "... norm:", np.linalg.norm(fc2_w[i]))
