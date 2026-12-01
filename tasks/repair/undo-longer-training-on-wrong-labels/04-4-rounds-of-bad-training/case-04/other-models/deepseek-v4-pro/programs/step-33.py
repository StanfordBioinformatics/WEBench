# WHY: Analyze SVD of each affected group to see if the first PC aligns with the target class.
import numpy as np

W2 = W['fc2_w']

groups = {'A': [2,3,8,10], 'B': [5,6,9,11]}
targets = {'A': 3, 'B': 6}

for gname, indices in groups.items():
    rows = W2[indices]  # 4x128
    U, S, Vt = np.linalg.svd(rows, full_matrices=False)
    print(f"Group {gname}: singular values: {S}")
    print(f"  Vt rows (first 2): norm={np.linalg.norm(Vt, axis=1)}")
    # Project each original row onto the first PC
    pc1 = Vt[0]
    for i, idx in enumerate(indices):
        proj = np.dot(rows[i], pc1)
        print(f"  Row {idx}: projection onto PC1 = {proj:.4f}, norm={np.linalg.norm(rows[i]):.4f}, cosine={proj/np.linalg.norm(rows[i]):.4f}")
    # Which row has the highest absolute projection?
    abs_proj = np.abs(np.dot(rows, pc1))
    print(f"  Highest abs projection: row {indices[np.argmax(abs_proj)]}")
    # Also check PC2
    pc2 = Vt[1]
    for i, idx in enumerate(indices):
        proj = np.dot(rows[i], pc2)
        print(f"  Row {idx}: projection onto PC2 = {proj:.4f}")
