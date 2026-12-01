# WHY: Package only previously constructed probes for further measurement.
# No image values, weights, or candidate maps are changed.
import numpy as np,json
from pathlib import Path
P=np.load("/work/probes_all.npy",mmap_mode="r")
meta=json.load(open("/work/probe_metadata.json"))
seen=np.isfinite(np.load("/work/measured_logits.npy")[:,0])
groups=[]
for breeds in [(1,7),(0,2)]:
    groups.extend([i for i,m in enumerate(meta) if m["kind"]=="portrait"
                   and m["breed"] in breeds and not seen[i]])
for coats in [(1,7),(3,6)]:
    groups.extend([i for i,m in enumerate(meta) if not seen[i] and
                   ((m["kind"]=="swatch" and m["breed"] in coats) or
                    (m["kind"]=="control" and m["coat"] in coats))])
assert len(groups)==len(set(groups))
chunks=[groups[i:i+16] for i in range(0,len(groups),16)]
for b,inds in enumerate(chunks):
    np.save(f"/work/probes/focus_{b:02d}.npy",P[inds])
json.dump(chunks,open("/work/focus_indices.json","w"))
print("Additional fixed probes",len(groups),"batches",[len(c) for c in chunks])
for b,c in enumerate(chunks):
    print(b,[(meta[i]["kind"],meta[i].get("breed"),meta[i].get("coat"),meta[i]["variant"]) for i in (c[0],c[-1])])
