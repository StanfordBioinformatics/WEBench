# WHY: inspect weights, check for equality, sparsity, etc.
import numpy as np

# List all arrays
arrays = ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4',
          'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
for name in arrays:
    arr = globals()[name]
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6f}, max={arr.max():.6f}")
    # print first few elements
    if arr.ndim == 2:
        print("  first row:", arr[0, :5])
    else:
        print("  first 5:", arr[:5])
