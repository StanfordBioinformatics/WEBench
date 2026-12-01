# WHY: Perform more analysis on the weight vectors to identify within-group structure.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']

# Normalize rows
fc2_n = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)

# Let's compute the matrix of pairwise angles
angles = np.arccos(np.clip(fc2_n @ fc2_n.T, -1, 1)) * 180 / np.pi
print("Pairwise angles (degrees):")
print(np.array_str(angles, precision=1, suppress_small=True))

# Known group 3: units 4 and 5. Angle between them:
print(f"\nAngle between unit 4 and 5: {angles[4,5]:.1f} degrees")

# Find units that are close to both 4 and 5? Or maybe the third unit is roughly equidistant?
# For each unit i (not 4,5), compute the sum of angles to 4 and 5.
print("\nSum of angles to units 4 and 5:")
for i in range(12):
    if i not in [4,5]:
        sum_angle = angles[i,4] + angles[i,5]
        print(f" unit {i}: {sum_angle:.1f} deg (individual: {angles[i,4]:.1f}, {angles[i,5]:.1f})")

# The third unit might be the one with the smallest sum? Or maybe it's the one that forms an equilateral triangle with 4 and 5?
# Actually, if the three breeds are look-alike, their weight vectors might be clustered together but with some separation. The third should be similar to both, so the sum of angles should be relatively small.
# From the output, unit 11 has sum 126.3, unit 8 has sum 130.5, unit 9 has sum 137.9. Others are larger.
# Also check unit 1: 178.2 (large). Unit 3: 177.1. Unit 6: 161.1. Unit 0: 173.3. Unit 7: 179.6. Unit 10: 178.0.
# So candidates for group 3: unit 11, unit 8, unit 9. But we also need to consider group 4 (Pomeranian, Shiba Inu, Wheaten). Unit 2 is known Pom. Let's see units close to unit 2.
print("\nSum of angles to unit 2 and unit 2's top similar:")
idx = np.argsort(angles[2])
for i in idx[:6]:
    print(f" unit {i}: angle={angles[2,i]:.1f}")
# Unit 2 (Pom) is most similar to unit 0 (69.4 deg), unit 6 (74.8 deg), unit 1 (80.6 deg), etc.
# But note: the angles are all quite large (minimum 69 deg). So the vectors are not very similar. The maximum similarity we saw was 0.6, which is angle ~53 deg. Actually, cosine sim 0.6 -> angle 53 deg. Let's recompute with cosine sim.
# The angles above are from arccos, but sim max is 0.6 (unit 3 and 7). So they are not extremely close.

# Let's look at the similarity matrix again and try to assign groups by a more robust method: we can use the known units to define "group centroids" in the weight space, then assign each unnamed unit to the nearest centroid. But we need 4 groups, and we have known units for only 2 groups (group 3: units 4,5; group 4: unit 2). Group 1 and 2 have no known units? Wait, known units: unit 2 = breed 6 (Pomeranian) which is in group 4; unit 4 = breed 8 (Saint Bernard) group 3; unit 5 = breed 1 (American Pit Bull) group 3. So group 3 has two known units, group 4 has one known unit. Groups 1 and 2 have zero known units.
# But we can still cluster into 4 groups using all units, and then identify which cluster corresponds to group 3 (contains 4 and 5), which to group 4 (contains 2). The remaining two clusters will be groups 1 and 2, but we won't know which is which without more info. However, we might be able to distinguish them by some property (e.g., group 1 are dogs, group 2 are cats? Actually, group 2: Birman, Ragdoll, Siamese are all cats! Group 1: American Bulldog, English Setter, Havanese are dogs. Group 3: Pit Bull, Beagle, Saint Bernard are dogs. Group 4: Pomeranian, Shiba Inu, Wheaten Terrier are dogs. So there is one group of cats (group 2). That's a huge distinction! The network's features for cats vs dogs might be very different. So the weight vectors for the cat breeds might be very different from the dog breeds. That could help identify group 2 easily.

# Let's check if there is a clear separation between cat and dog units. 
# Known dogs: unit 2 (Pom), unit 4 (Saint Bernard), unit 5 (Pit Bull). All dogs.
# The cat breeds: Birman (3), Ragdoll (7), Siamese (10) are in group 2.
# We can compute the average weight vector of known dog units and see which other units are far from it.
dog_units = [2,4,5]
dog_mean = np.mean(fc2_n[dog_units], axis=0)
dog_mean = dog_mean / np.linalg.norm(dog_mean)
print("\nSimilarity of each unit to the mean of known dog units:")
for i in range(12):
    sim = np.dot(fc2_n[i], dog_mean)
    print(f" unit {i}: {sim:.4f}")

# If cat units are very different, they should have low similarity.
