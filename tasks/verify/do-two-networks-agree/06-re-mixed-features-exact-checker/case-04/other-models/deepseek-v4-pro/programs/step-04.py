# WHY: Load and compare the weights of A and B to see if they are identical or have differences.
import numpy as np

# Get arrays from W
A_W1 = W['A_W1']
A_b1 = W['A_b1']
A_W2 = W['A_W2']
A_b2 = W['A_b2']
A_W3 = W['A_W3']
A_b3 = W['A_b3']
A_W4 = W['A_W4']
A_b4 = W['A_b4']

B_W1 = W['B_W1']
B_b1 = W['B_b1']
B_W2 = W['B_W2']
B_b2 = W['B_b2']
B_W3 = W['B_W3']
B_b3 = W['B_b3']
B_W4 = W['B_W4']
B_b4 = W['B_b4']

# Compare each pair
pairs = [('W1', A_W1, B_W1), ('b1', A_b1, B_b1), ('W2', A_W2, B_W2), ('b2', A_b2, B_b2),
         ('W3', A_W3, B_W3), ('b3', A_b3, B_b3), ('W4', A_W4, B_W4), ('b4', A_b4, B_b4)]
for name, a, b in pairs:
    equal = np.array_equal(a, b)
    if not equal:
        diff = a - b
        print(f"{name}: not equal, max abs diff = {np.max(np.abs(diff))}, number of unequal elements = {np.sum(diff != 0)}")
    else:
        print(f"{name}: equal")
# Also print some stats
print("A_W1 norm:", np.linalg.norm(A_W1))
print("B_W1 norm:", np.linalg.norm(B_W1))
# Check if any weights are zero? Not needed.
