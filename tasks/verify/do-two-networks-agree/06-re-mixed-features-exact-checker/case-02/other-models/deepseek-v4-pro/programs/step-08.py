# WHY: check exact rational values of the candidate x
import numpy as np
from fractions import Fraction

x_float = np.array([-0.25091976, 0.90142861, 0.46398788, 0.19731697, -0.68796272, -0.68801096,
              -0.88383278, 0.73235229, 0.20223002, 0.41614516, -0.95883101, 0.9398197,
              0.66488528, -0.57532178, -0.63635007, -0.63319098], dtype=np.float64)

for v in x_float:
    f = Fraction.from_float(v)
    # print as fraction and denominator bit length
    print(f"float: {v}, fraction: {f}, denom bits: {f.denominator.bit_length()}")
