# WHY: Check row log-partitions at the natural scale of the fc2 coefficients, and alignment of within-pair contrast magnitudes across fc1 units.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(linewidth=150,precision=3,suppress=True)
a=W['fc2_w']; S=W['fc1_w']; a-=0 if a.flags.writeable else 0
