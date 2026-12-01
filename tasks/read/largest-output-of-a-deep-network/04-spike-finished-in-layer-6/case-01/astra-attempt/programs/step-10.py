# WHY: Save the maximiser and maximum obtained from global LP analysis and verified by EXECUTE pass 1.
import numpy as np
x=np.array([-29,48,27,-20,10,-23,22,1,-45,-40,-3,-28],dtype=np.float64)/64.0
M=np.array([10.415374755859375],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=M)
print("maximiser:",x)
print("maximum:",M)
