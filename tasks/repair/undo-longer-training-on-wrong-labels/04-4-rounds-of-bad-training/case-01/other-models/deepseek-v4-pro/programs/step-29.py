# WHY: Create candidate networks for reading h slices, and generate random input sets for data collection.
import numpy as np
import os

# Load source weights
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# Create 11 slice candidates
for k in range(11):
    start = k * 12
    end = min((k+1)*12, 128)
    length = end - start
    W2_new = np.zeros((12, 128), dtype=np.float64)
    for i in range(length):
        W2_new[i, start + i] = 1.0
    b2_new = np.zeros(12, dtype=np.float64)
    
    # Difference
    dW = W2_new - fc2_w
    db = b2_new - fc2_b
    V2 = np.concatenate([dW, db[:, None]], axis=1)  # 12x129
    
    U1 = np.zeros((128, 12), dtype=np.float64)
    V1 = np.zeros((12, 129), dtype=np.float64)
    U2 = np.eye(12, dtype=np.float64)
    
    np.savez(f'/work/cand_{k}.npz', U1=U1, V1=V1, U2=U2, V2=V2)

# Generate 3 sets of 16 random inputs (uniform in [-2,2])
rng = np.random.default_rng(42)
for s in range(3):
    inputs = rng.uniform(-2, 2, (16, 3, 64, 64)).astype(np.float64)
    np.save(f'/work/inputs_set{s}.npy', inputs)

print("Created 11 candidates and 3 input sets.")
