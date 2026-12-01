# WHY: Measure alignment between the two head weight matrices as corroborating evidence of output suppression.
import numpy as np
U = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
s = U.sum(axis=1)
s_centered = s - s.mean()
s_centered /= np.linalg.norm(s_centered)
print("unit   fc2 alignment with centered fc1 row sums   weight correlation")
for j in range(12):
    r = V[j] - V[j].mean()
    alignment = r @ s_centered
    correlation = alignment / np.linalg.norm(r)
    print(f"{j:2d}       {alignment: .6f}                         {correlation: .6f}")
print("\nWithin-group weight contrasts against the other three units:")
for group in ([0,3,5,8], [1,2,6,7], [4,9,10,11]):
    for j in group:
        others = [k for k in group if k != j]
        contrast = V[j] - V[others].mean(axis=0)
        print(j, "mean contrast", round(contrast.mean(), 6),
              "alignment contrast", round(contrast @ s_centered, 6))
