# WHY: Examine source weights in detail
import numpy as np

W = W['W']
U = W['U']
b = W['b']
V = W['V']
c = W['c']

print("W shape:", W.shape)
print("U shape:", U.shape)
print("b shape:", b.shape)
print("V shape:", V.shape)
print("c shape:", c.shape)

# Look at sparsity
print("W zeros:", np.count_nonzero(W==0), "/", W.size)
print("U zeros:", np.count_nonzero(U==0))
print("b zeros:", np.count_nonzero(b==0))
print("V zeros:", np.count_nonzero(V==0))

# Look at unique values in W
unique_W = np.unique(W)
print("Unique values in W:", len(unique_W))
print("Some W values:", unique_W[:20])

# Are there many powers of two?
print("Powers of two in W?")
for val in unique_W[:50]:
    if val != 0:
        log2 = np.log2(np.abs(val))
        if np.abs(log2 - np.round(log2)) < 1e-6:
            print(f"  {val} is 2^{int(np.round(log2))}")

# b values
print("b unique:", np.unique(b)[:20])
print("c:", c)

# V values
print("V unique values:", np.unique(V)[:30])

# Check if any column of W is all zeros?
zero_cols = np.where(np.all(W == 0, axis=0))[0]
print("Columns of W all zero:", zero_cols)
zero_rows = np.where(np.all(W == 0, axis=1))[0]
print("Rows of W all zero:", zero_rows)

# Check U
print("U:")
print(U[:10])
