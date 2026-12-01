# WHY: inspect the source weight arrays (shapes, sparsity, scale structure) to recover the hand-built design; weights-only analysis
import numpy as np, os
np.set_printoptions(linewidth=250, precision=6, suppress=True)
print(os.listdir('/work'))
try:
    print(type(W))
    print(W.keys() if hasattr(W,'keys') else None)
except Exception as e:
    print('err', e)
