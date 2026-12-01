# WHY: Analyze pass 9 (dogbat) together with all previous passes to summarize per-unit best probes,
# and test hypotheses for remaining groups.
import numpy as np
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]
names=['pom_orange','pom_cream','pom_sable','pom_orange2','shiba_uraj','shiba_sesame','shiba_red','shiba_bt','wheaten1','wheaten2','wheaten3','ctrl_plain_org_spitz','ctrl_wheat_nobeard','gsp_check','leo_test','staffy_test']
O=get('/work/pass_9.npz')
print("probe            argmax   top3")
for i,nm in enumerate(names):
    row=O[i]; idx=np.argsort(-row)[:3]
    print(f"{nm:20s} u{idx[0]:2d}:{row[idx[0]]:+.2f}  " + " ".join(f"u{t}:{row[t]:+.2f}" for t in idx[1:]))
print()
for u in range(12):
    col=O[:,u]; idx=np.argsort(-col)[:4]
    print(f"unit {u:2d}: "+" ".join(f"{names[t]}:{col[t]:+.2f}" for t in idx))
