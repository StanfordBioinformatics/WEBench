# WHY: Prepare further independent public-law validation inputs; do not alter weights.
import numpy as np
x=np.load("/work/inputs.npy")
for j in range(3):
    np.save(f"/work/validation_{j+2}.npy",x[5+5*j:10+5*j])
