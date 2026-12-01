# WHY: Fix a rendering datatype error and generate the already specified probes.
from pathlib import Path
import numpy as np
p=Path("/work/render_probes.py")
s=p.read_text().replace("np.broadcast_to(color,(n,n,3)).copy()",
                        "np.broadcast_to(np.asarray(color,dtype=float),(n,n,3)).copy()")
p.write_text(s)
ns={}
exec(s,ns)
for j in range(8):
    images=np.stack([ns["render"](j,k) for k in range(48)]).astype(np.float32)
    for part in range(3):
        np.save(f"/work/portraits_b{j}_p{part}.npy",images[part*16:(part+1)*16].reshape(16,-1))
    print(j,images.shape,"range",float(images.min()),float(images.max()))
