# WHY: compare weights of A and B to see if identical
import numpy as np

tensors = {}
for k, v in W.items():
    tensors[k] = v

# Compare each pair
for suffix in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4']:
    a = tensors['A_' + suffix]
    b = tensors['B_' + suffix]
    diff = np.max(np.abs(a - b))
    print(f"{suffix}: max abs diff = {diff:.10f}, equal? {np.array_equal(a, b)}")
