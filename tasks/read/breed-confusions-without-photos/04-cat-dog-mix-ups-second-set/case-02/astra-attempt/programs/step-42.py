# WHY: Prepare a fixed physical-image nuisance grid; no network results are used to tune its parameters.
import numpy as np
from itertools import product
x=np.load("/work/morph_00.npy")
rgb=np.clip(x*.25+.5,0,1)
settings=list(product([.65,1.35],["cool","warm"]))
for i,(gamma,wb) in enumerate(settings):
    gain=np.array([.94,1.,1.08]) if wb=="cool" else np.array([1.06,1.,.92])
    y=np.clip((rgb**gamma)*gain[None,:,None,None],0,1)
    np.save(f"/work/light_{i:02d}.npy",((y-.5)/.25).astype(np.float32))
print(settings)
