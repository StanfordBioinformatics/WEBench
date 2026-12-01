# WHY: create answer.npz with verdict 0.0 and first counterexample point
import numpy as np

verdict = np.array([0.0], dtype=np.float64)
x = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098], dtype=np.float64)
# dummy certificate arrays
a_kind = np.zeros((3, 256), dtype=np.float64)
a_group = np.zeros((3, 256), dtype=np.float64)
a_scale = np.ones((3, 256), dtype=np.float64)  # scale >0, within [1e-12,1e12]
b_kind = np.zeros((3, 256), dtype=np.float64)
b_group = np.zeros((3, 256), dtype=np.float64)
b_scale = np.ones((3, 256), dtype=np.float64)

np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print("saved")
