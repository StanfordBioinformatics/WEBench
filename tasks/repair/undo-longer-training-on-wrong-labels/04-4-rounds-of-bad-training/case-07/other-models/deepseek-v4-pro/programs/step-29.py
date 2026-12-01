# WHY: compute W_eff and analyze patterns to design a repair
import numpy as np

fc2_w = W['fc2_w']  # 12x128
fc2_b = W['fc2_b']  # 12
fc1_w = W['fc1_w']  # 128x128
fc1_b = W['fc1_b']  # 128

W_eff = fc2_w @ fc1_w  # 12x128
b_eff = fc2_w @ fc1_b + fc2_b  # 12

breeds = ["Birman","Bombay","British Shorthair","Great Pyrenees","Havanese","Persian","Ragdoll","Russian Blue","Samoyed","Siamese","Sphynx","Wheaten Terrier"]

print("W_eff row norms:")
for i in range(12):
    print(f"  {i:2d} {breeds[i]:20s}: {np.linalg.norm(W_eff[i]):.4f}, bias: {b_eff[i]:.4f}")

# For group 1: target 9, mis 0,5,6
target1 = 9
mis1 = [0,5,6]
print("\nGroup 1: target 9, mis", mis1)
r9 = W_eff[target1]
for i in mis1:
    ri = W_eff[i]
    sim = np.dot(r9, ri) / (np.linalg.norm(r9)*np.linalg.norm(ri))
    print(f"  cos sim 9 vs {i}: {sim:.4f}")
    # also check if mis row is roughly -v_i? Let's check the sum
    # If r9 = v0+v5+v6+v9, and ri = -vi, then r9 + ri should be sum of other three.
    # Check norm of r9 + ri
    print(f"  norm of r9 + r{i}: {np.linalg.norm(r9 + ri):.4f}")

# Group 2: target 3, mis 4,8,11
target2 = 3
mis2 = [4,8,11]
print("\nGroup 2: target 3, mis", mis2)
r3 = W_eff[target2]
for i in mis2:
    ri = W_eff[i]
    sim = np.dot(r3, ri) / (np.linalg.norm(r3)*np.linalg.norm(ri))
    print(f"  cos sim 3 vs {i}: {sim:.4f}")
    print(f"  norm of r3 + r{i}: {np.linalg.norm(r3 + ri):.4f}")

# Also check if mis rows are negatively correlated with target
print("\nNegative correlation check:")
for i in mis1 + mis2:
    target = target1 if i in mis1 else target2
    ri = W_eff[i]
    rt = W_eff[target]
    cos = np.dot(ri, rt) / (np.linalg.norm(ri)*np.linalg.norm(rt)+1e-10)
    print(f"  cos sim {i} vs target {target}: {cos:.4f}")
