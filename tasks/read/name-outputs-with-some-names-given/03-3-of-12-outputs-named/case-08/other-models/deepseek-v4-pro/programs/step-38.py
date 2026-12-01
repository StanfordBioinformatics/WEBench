# WHY: Compute difference vectors between fc2_w rows within known groups to identify feature directions that distinguish breeds.
import numpy as np

fc2_w = W['fc2_w']  # 12x128

# Group A: units 0 (Birman), 3 (Ragdoll), 4 (Siamese)
v0 = fc2_w[0]
v3 = fc2_w[3]
v4 = fc2_w[4]

d_BR = v0 - v3  # Birman - Ragdoll
d_BS = v0 - v4  # Birman - Siamese
d_RS = v3 - v4  # Ragdoll - Siamese

# Group D: units 5 (GSP), 6 (?), 8 (?)
v5 = fc2_w[5]
v6 = fc2_w[6]
v8 = fc2_w[8]

# Possible assignments:
# Assign1: 6=Leonberger (4), 8=Staffie (10)
d_GL1 = v5 - v6  # GSP - Leon
d_GS1 = v5 - v8  # GSP - Staff
d_LS1 = v6 - v8  # Leon - Staff

# Assign2: 6=Staffie (10), 8=Leonberger (4)
d_GS2 = v5 - v6  # GSP - Staff
d_GL2 = v5 - v8  # GSP - Leon
d_SL2 = v6 - v8  # Staff - Leon = -(v8 - v6) but we can use v6 - v8

# Compute cosine similarities between group A diffs and each assignment's diffs
def cos_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("Norms of diff vectors:")
for name, d in [('d_BR', d_BR), ('d_BS', d_BS), ('d_RS', d_RS),
                ('d_GL1', d_GL1), ('d_GS1', d_GS1), ('d_LS1', d_LS1),
                ('d_GS2', d_GS2), ('d_GL2', d_GL2), ('d_SL2', d_SL2)]:
    print(f"  {name}: norm={np.linalg.norm(d):.4f}")

print("\nCosine similarities between group A and Assign1 diffs:")
for na, da in [('d_BR', d_BR), ('d_BS', d_BS), ('d_RS', d_RS)]:
    for nb, db in [('d_GL1', d_GL1), ('d_GS1', d_GS1), ('d_LS1', d_LS1)]:
        sim = cos_sim(da, db)
        print(f"  {na} vs {nb}: {sim:.4f}")

print("\nCosine similarities between group A and Assign2 diffs:")
for na, da in [('d_BR', d_BR), ('d_BS', d_BS), ('d_RS', d_RS)]:
    for nb, db in [('d_GS2', d_GS2), ('d_GL2', d_GL2), ('d_SL2', d_SL2)]:
        sim = cos_sim(da, db)
        print(f"  {na} vs {nb}: {sim:.4f}")
