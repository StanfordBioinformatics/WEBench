# WHY: Analyze the output of sensitivity-based inputs to see which units respond to each other.
import numpy as np

out = np.load('/work/pass_4.npz')['source__outputs']  # (12, 12)
print("Outputs (rows = input for unit, columns = unit):")
print(np.array_str(out, precision=3, suppress_small=True))

# For each input (row), which unit has the maximum logit?
max_units = np.argmax(out, axis=1)
print("\nMax logit unit for each sensitivity input:")
for i in range(12):
    print(f" Input designed for unit {i}: max unit {max_units[i]} with value {out[i, max_units[i]]:.4f}")

# Also, which unit has the minimum?
min_units = np.argmin(out, axis=1)
print("\nMin logit unit for each sensitivity input:")
for i in range(12):
    print(f" Input designed for unit {i}: min unit {min_units[i]} with value {out[i, min_units[i]]:.4f}")
