# WHY: Analyze pass_4 outputs for all units to identify which units respond to specific breed features.
import numpy as np

data = np.load('/work/pass_4.npz')
outputs = data['source__outputs']  # 16x12

# Input descriptions from pass_4 generation (probe_v3.npy creation)
desc = [
    "0: round blue-gray (BSH-like)",
    "1: sleek blue-gray (RB-like)",
    "2: silver spotted (Mau-like)",
    "3: red-tan+white chest (Shiba-like)",
    "4: small orange fluffy (Pom-like)",
    "5: wheat folded ears (Wheaten-like)",
    "6: liver+white chest (GSP-like)",
    "7: golden+black mask (Leon-like)",
    "8: red+white chest muscular (Staffie-like)",
    "9: cream+brown points no white (Siamese-like)",
    "10: cream+brown pts+white paws (Birman-like)",
    "11: cream+brown pts+white paws+chin (Ragdoll-like)",
    "12: round blue-gray v2 (BSH-like)",
    "13: sleek silver no spots (silver solid)",
    "14: red-tan no white chest (Shiba variant)",
    "15: wheat erect ears (Wheaten variant)"
]

print("Logits for each unit across inputs:")
for u in range(12):
    print(f"\nUnit {u}:")
    for i in range(16):
        print(f"  {desc[i]}: {outputs[i,u]:.4f}")

# Also compute argmax for each unit
print("\n\nBest input for each unit:")
for u in range(12):
    best_i = np.argmax(outputs[:, u])
    print(f"Unit {u}: best input {best_i} ({desc[best_i]}) with logit {outputs[best_i, u]:.4f}")
