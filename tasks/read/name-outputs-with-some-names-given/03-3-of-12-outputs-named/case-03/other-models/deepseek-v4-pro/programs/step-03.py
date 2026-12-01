# WHY: Examine the final classifier weights to see if we can identify breed relationships.
import numpy as np

# Extract the relevant arrays
fc2_w = W['fc2_w']  # (12, 128)
fc2_b = W['fc2_b']  # (12,)
fc1_w = W['fc1_w']  # (128, 128)
fc1_b = W['fc1_b']  # (128,)
known_units = W['known_units']  # (12,) with -1 or breed index
names_onehot = W['names_onehot']  # (12, 30)

print("known_units:", known_units)
# known_units: unit 2 = 6 (Pomeranian), unit 4 = 8 (Saint Bernard), unit 5 = 1 (American Pit Bull Terrier)
# Note: breed indices here are the listed breed indices (0..11), not the 30-list index.

# Let's list the 12 breeds with their listed index (0..11) and 30-list index
breed_listed = ["American Bulldog", "American Pit Bull Terrier", "Beagle", "Birman", "English Setter", 
                "Havanese", "Pomeranian", "Ragdoll", "Saint Bernard", "Shiba Inu", "Siamese", "Wheaten Terrier"]
breed_30_idx = [9, 10, 12, 2, 15, 18, 22, 6, 24, 27, 8, 29]
print("Breeds (listed index, 30-idx, name):")
for j in range(12):
    print(f"  {j}: {breed_30_idx[j]} {breed_listed[j]}")

# Groups (by listed index):
# Group 1: 0 (American Bulldog), 4 (English Setter), 5 (Havanese)
# Group 2: 3 (Birman), 7 (Ragdoll), 10 (Siamese)
# Group 3: 1 (American Pit Bull), 2 (Beagle), 8 (Saint Bernard)
# Group 4: 6 (Pomeranian), 9 (Shiba Inu), 11 (Wheaten Terrier)

# Known units:
# unit 2 -> listed breed 6 (Pomeranian) [group 4]
# unit 4 -> listed breed 8 (Saint Bernard) [group 3]
# unit 5 -> listed breed 1 (American Pit Bull) [group 3]

# Compute cosine similarity between rows of fc2_w
def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

sim_fc2 = np.zeros((12, 12))
for i in range(12):
    for j in range(12):
        sim_fc2[i, j] = cosine_sim(fc2_w[i], fc2_w[j])

print("\nCosine similarity between fc2_w rows:")
print(np.array_str(sim_fc2, precision=3, suppress_small=True))

# Also compute effective weight from g to logits: W_eff = fc2_w @ fc1_w
W_eff = fc2_w @ fc1_w  # (12, 128)
sim_eff = np.zeros((12, 12))
for i in range(12):
    for j in range(12):
        sim_eff[i, j] = cosine_sim(W_eff[i], W_eff[j])

print("\nCosine similarity between W_eff rows:")
print(np.array_str(sim_eff, precision=3, suppress_small=True))

# Let's also look at the biases
print("\nfc2_b:", fc2_b)
print("fc1_b norm:", np.linalg.norm(fc1_b))

# Check if any rows of fc2_w are particularly aligned with each other
# Let's see the similarity of known units to all others
print("\nSimilarity of known unit 2 (Pomeranian) with others (fc2_w):")
print(sim_fc2[2])
print("\nSimilarity of known unit 4 (Saint Bernard) with others (fc2_w):")
print(sim_fc2[4])
print("\nSimilarity of known unit 5 (American Pit Bull) with others (fc2_w):")
print(sim_fc2[5])
