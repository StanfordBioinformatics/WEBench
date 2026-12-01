# WHY: Organize pass 3 results into a table and print per-probe top units with margins, then
# design a new probe batch targeting dog units {5,6,8} and {9,10,11}, and cat group {1,2,7}.
import numpy as np
d=np.load('/work/pass_3.npz')
k=[v for v in d.files if 'output' in v][0]
O=d[k]  # (16,12)
order=['siamese','birman','ragdoll','bsh','rblue','mau_sil','mau_brz','pom','shiba','wheaten','leo','staffy','gsp','gsp2','blackcat','tabby']
print("probe        argmax_unit top3 (unit:val)")
for i,nm in enumerate(order):
    row=O[i]; idx=np.argsort(-row)[:3]
    print(f"{nm:12s} u{idx[0]}:{row[idx[0]]:+.2f}  " + " ".join(f"u{t}:{row[t]:+.2f}" for t in idx[1:]))
print()
print("per-unit best probe:")
for u in range(12):
    col=O[:,u]; idx=np.argsort(-col)[:3]
    print(f"unit {u:2d}: " + " ".join(f"{order[t]}:{col[t]:+.2f}" for t in idx))
