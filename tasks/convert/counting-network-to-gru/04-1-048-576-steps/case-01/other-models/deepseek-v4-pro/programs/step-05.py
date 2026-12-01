# WHY: List files in /work and try to load source arrays
import os
import numpy as np

print("Files in /work:")
for f in os.listdir('/work'):
    print(f)

# Try to load common patterns
for name in ['W.npy', 'U.npy', 'b.npy', 'V.npy', 'c.npy', 'source.npz', 'weights.npz']:
    path = f'/work/{name}'
    if os.path.exists(path):
        print(f"Found {name}")
