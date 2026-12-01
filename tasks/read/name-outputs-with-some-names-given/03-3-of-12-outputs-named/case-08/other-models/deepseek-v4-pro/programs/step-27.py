# WHY: Analyze pass_2 outputs to map input filters to output units and infer unit-to-breed mapping.
import numpy as np

data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']  # 12x12, row i = input filter for unit i, columns = output units
print("Outputs shape:", outputs.shape)
# For each input unit u (row), which output unit has max logit?
max_out = np.argmax(outputs, axis=1)
max_val = np.max(outputs, axis=1)
for u in range(12):
    print(f"Filter for unit {u} -> max output unit {max_out[u]} with logit {max_val[u]:.4f}")

# Also compute confusion: for each output unit v, which input filter gives max logit?
max_in = np.argmax(outputs, axis=0)
max_in_val = np.max(outputs, axis=0)
for v in range(12):
    print(f"Output unit {v} -> max input filter {max_in[v]} with logit {max_in_val[v]:.4f}")

# Let's also compute correlation between rows (input filters' output patterns)
corr_rows = np.corrcoef(outputs)
print("\nCorrelation of output patterns across input filters:")
print(np.round(corr_rows, 3))

# And correlation of columns (output units' responses across filters)
corr_cols = np.corrcoef(outputs.T)
print("\nCorrelation of output units' responses across filters:")
print(np.round(corr_cols, 3))
