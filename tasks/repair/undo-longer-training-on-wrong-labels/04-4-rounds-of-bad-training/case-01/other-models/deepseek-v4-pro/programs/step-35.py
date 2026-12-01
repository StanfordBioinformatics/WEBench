# WHY: Test the hypothesis that faulty rows for affected classes are negative of healthy rows, and target rows are sums.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Group 1: 0 (target), 5,7,10 (affected)
v5 = -fc2_w[5]
v7 = -fc2_w[7]
v10 = -fc2_w[10]
v0 = fc2_w[0] + fc2_w[5] + fc2_w[7] + fc2_w[10]  # r0_f + r5_f + r7_f + r10_f
# Group 2: 11 (target), 1,2,6 (affected)
v1 = -fc2_w[1]
v2 = -fc2_w[2]
v6 = -fc2_w[6]
v11 = fc2_w[11] + fc2_w[1] + fc2_w[2] + fc2_w[6]

# Print norms and correlations
print("Group1 norms: v0: {:.4f}, v5: {:.4f}, v7: {:.4f}, v10: {:.4f}".format(
    np.linalg.norm(v0), np.linalg.norm(v5), np.linalg.norm(v7), np.linalg.norm(v10)))
print("Group1 correlations:")
for a, b in [(v0,v5), (v0,v7), (v0,v10), (v5,v7), (v5,v10), (v7,v10)]:
    cos = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
    print(f"  cos={cos:.4f}")

print("Group2 norms: v11: {:.4f}, v1: {:.4f}, v2: {:.4f}, v6: {:.4f}".format(
    np.linalg.norm(v11), np.linalg.norm(v1), np.linalg.norm(v2), np.linalg.norm(v6)))
print("Group2 correlations:")
for a, b in [(v11,v1), (v11,v2), (v11,v6), (v1,v2), (v1,v6), (v2,v6)]:
    cos = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10)
    print(f"  cos={cos:.4f}")

# Now create new W2 and b2
W2_new = np.copy(fc2_w)
b2_new = np.copy(fc2_b)

W2_new[0] = v0
W2_new[5] = v5
W2_new[7] = v7
W2_new[10] = v10

W2_new[11] = v11
W2_new[1] = v1
W2_new[2] = v2
W2_new[6] = v6

# Biases: maybe similar?
# For group1: b0 = b0_f + b5_f + b7_f + b10_f? Or something else.
# Let's try: b0 = b0_f + b5_f + b7_f + b10_f; b5 = -b5_f, etc.
b0_f = fc2_b[0]
b5_f = fc2_b[5]
b7_f = fc2_b[7]
b10_f = fc2_b[10]
b11_f = fc2_b[11]
b1_f = fc2_b[1]
b2_f = fc2_b[2]
b6_f = fc2_b[6]

b2_new[0] = b0_f + b5_f + b7_f + b10_f  # 0.088 -0.039 -0.059 -0.094 = -0.104
b2_new[5] = -b5_f  # 0.039
b2_new[7] = -b7_f  # 0.059
b2_new[10] = -b10_f  # 0.094

b2_new[11] = b11_f + b1_f + b2_f + b6_f  # -0.092 -0.056 -0.065 -0.080 = -0.293
b2_new[1] = -b1_f  # 0.056
b2_new[2] = -b2_f  # 0.065
b2_new[6] = -b6_f  # 0.080

print("\nOriginal b2:", fc2_b)
print("New b2:", b2_new)

# Create edit
delta_W = W2_new - fc2_w
delta_b = b2_new - fc2_b

U2 = np.eye(12)
V2 = np.concatenate([delta_W, delta_b.reshape(-1,1)], axis=1)

U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

np.savez('/work/answer_flip.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Saved candidate to /work/answer_flip.npz")
