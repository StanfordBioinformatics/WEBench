# WHY: Save the MILP-derived maximizer and its EXECUTE-verified maximum in the required format.
import numpy as np
x=np.array([-0.140625,0.46875,0.515625,-0.15625,-0.703125,0.6875,
            0.5,-0.4375,0.515625,-0.21875,-0.65625,-0.5],dtype=np.float64)
maximum=np.array([18.959381103515625],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=maximum)
print("Saved /work/answer.npz")
