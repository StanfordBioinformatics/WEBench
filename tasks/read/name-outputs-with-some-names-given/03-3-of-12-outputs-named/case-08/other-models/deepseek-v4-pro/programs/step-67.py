# WHY: Analyze pass_2 outputs to find top-3 responses for each filter input.
import numpy as np

data = np.load('/work/pass_2.npz')
outputs = data['source__outputs']  # 12x12

print("For each filter input (row), the top-3 output units and logits:")
for u in range(12):
    row = outputs[u]
    top3 = np.argsort(row)[-3:][::-1]
    print(f"Filter unit {u}: top outputs: ", end="")
    for v in top3:
        print(f"{v}({row[v]:.2f}) ", end="")
    print()
