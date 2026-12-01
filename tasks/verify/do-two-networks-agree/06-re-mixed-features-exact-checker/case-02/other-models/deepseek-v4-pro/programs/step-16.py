# WHY: compute first unit pre-activation and compare with expected
import numpy as np
A_W1 = W['A_W1']
A_b1 = W['A_b1']
x = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098])
print("A_W1[0,:5]:", A_W1[0,:5])
print("A_b1[0]:", A_b1[0])
z0 = np.dot(A_W1[0], x) + A_b1[0]
print("z0:", z0)
