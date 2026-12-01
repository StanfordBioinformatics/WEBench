# WHY: Prepare diagnostic inputs from saved EXECUTE outputs using only clipping and quantization.
import numpy as np
R=np.load("/work/pass_17.npz")
X=np.round(16*np.clip(R["source__decoded"],0,1))/16
np.save("/work/projected_strokes.npy",X)
print("Prepared projected diagnostic inputs:",X.shape)
