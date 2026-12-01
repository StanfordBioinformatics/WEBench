# WHY: Corroborate the diagnosis using output-weight geometry and incoming-weight norms only.
import numpy as np
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
incoming_norm = np.linalg.norm(A, axis=1)
centered = F - F.mean(axis=0, keepdims=True)
winner = F.argmax(axis=0)
strong = incoming_norm >= np.median(incoming_norm)
print("unit centered_mean positive_mass top10_mean column_wins strong_column_wins")
for j in range(12):
    print(j, *[round(float(v), 6) for v in
               (centered[j].mean(), np.maximum(F[j], 0).sum(),
                np.sort(F[j])[-10:].mean(), (winner == j).sum(),
                ((winner == j) & strong).sum())])
U, s, Vt = np.linalg.svd(centered, full_matrices=False)
print("Singular values:", np.round(s, 4))
print("Output-row coordinates in first three weight principal directions:")
print(np.round(U[:, :3] * s[:3], 4))
print("Largest outgoing weights and their incoming-row norms:")
for j in range(12):
    inds = np.argsort(F[j])[-5:][::-1]
    print(j, [(int(k), round(float(F[j,k]), 4),
               round(float(incoming_norm[k]), 4)) for k in inds])
