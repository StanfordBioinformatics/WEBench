# WHY: Write the MILP solution, confirmed by EXECUTE pass 1, in the required schema.
import numpy as np
x=np.array([0.515625,-0.46875,-0.53125,-0.140625,-0.0625,0.140625,
            0.09375,-0.59375,-0.0625,-0.75,0.515625,-0.6875],dtype=np.float64)
maximum=np.array([7.981231689453125],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=maximum)
print("Saved /work/answer.npz")
