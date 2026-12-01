# WHY: Generate diverse inputs to probe the network's predictions, stored in batches.
import numpy as np
import os

np.random.seed(123)  # arbitrary seed

batches = []
# Batch 0: normal std=0.1
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 0.1
batches.append(x.reshape(16, -1))

# Batch 1: normal std=1
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 1.0
batches.append(x.reshape(16, -1))

# Batch 2: normal std=10
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 10.0
batches.append(x.reshape(16, -1))

# Batch 3: normal std=100
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 100.0
batches.append(x.reshape(16, -1))

# Batch 4: uniform [-2,2]
x = np.random.uniform(-2, 2, size=(16, 3, 64, 64)).astype(np.float32)
batches.append(x.reshape(16, -1))

# Batch 5: uniform [-100,100]
x = np.random.uniform(-100, 100, size=(16, 3, 64, 64)).astype(np.float32)
batches.append(x.reshape(16, -1))

# Batch 6: constant images
constants = [-100, -10, -2, -1, 0, 1, 2, 10, 100]
x = np.zeros((16, 3, 64, 64), dtype=np.float32)
for i in range(min(16, len(constants))):
    x[i] = constants[i]
batches.append(x.reshape(16, -1))

# Batch 7: single random pixel extreme
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 0.1
for i in range(16):
    c = np.random.randint(0,3)
    h = np.random.randint(0,64)
    w = np.random.randint(0,64)
    x[i, c, h, w] = np.random.choice([-100, 100])
batches.append(x.reshape(16, -1))

# Batch 8: random 8x8 patch extreme
x = np.random.randn(16, 3, 64, 64).astype(np.float32) * 0.1
for i in range(16):
    c = np.random.randint(0,3)
    h = np.random.randint(0,57)
    w = np.random.randint(0,57)
    x[i, c, h:h+8, w:w+8] = np.random.choice([-100, 100])
batches.append(x.reshape(16, -1))

# Batch 9: sinusoidal patterns
x = np.zeros((16, 3, 64, 64), dtype=np.float32)
for i in range(16):
    freq = np.random.uniform(0.5, 5.0, size=(3,))
    phase = np.random.uniform(0, 2*np.pi, size=(3,))
    for c in range(3):
        for h in range(64):
            for w in range(64):
                x[i, c, h, w] = np.sin(freq[c] * h / 64 * 2*np.pi + phase[c]) * np.cos(freq[c] * w / 64 * 2*np.pi) * 100
batches.append(x.reshape(16, -1))

# Save each batch
for i, batch in enumerate(batches):
    np.save(f'/work/batch_{i}.npy', batch)
    print(f"Saved batch_{i}.npy with shape {batch.shape}")

print("Done generating 10 batches.")
