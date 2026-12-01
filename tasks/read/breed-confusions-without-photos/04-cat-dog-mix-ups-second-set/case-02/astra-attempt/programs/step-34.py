# WHY: Construct predetermined local geometric counterfactuals, without optimizing against outputs.
import numpy as np
from scipy.ndimage import map_coordinates
orig=np.load("/work/morph_00.npy")
yy,xx=np.mgrid[0:64,0:64].astype(float)
X=(xx+.5)/64;Y=(yy+.5)/64
for name,kind,scale in [("muzzle_short","muzzle",.65),("muzzle_long","muzzle",1.4),
                        ("ears_short","ears",.65),("ears_tall","ears",1.35)]:
    out=[]
    for n,img in enumerate(orig):
        k=n//4
        r=np.random.default_rng(88100+k*133)
        r.normal(size=(160,160))
        cx=.5+r.uniform(-.02,.02);cy=.48+r.uniform(-.02,.02)
        U=(X-cx)/.255;V=(Y-cy)/.255
        if kind=="muzzle":
            target=(V+.12)/scale-.12
            mask=(V>-.12)*np.exp(-(U/.75)**8-((V-.20)/.85)**8)
        else:
            target=(V+.55)/scale-.55
            mask=(V<-.55)*np.exp(-((np.abs(U)-.65)/.75)**8)
        mapped=V+mask*(target-V)
        ysrc=(cy+.255*mapped)*64-.5
        out.append(np.stack([map_coordinates(img[c],[ysrc,xx],order=1,mode="nearest") for c in range(3)]))
    np.save(f"/work/{name}.npy",np.stack(out).astype(np.float32))
print("Prepared four fixed geometry contrasts.")
