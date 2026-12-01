# WHY: Split the 10 LP-relaxation witness candidates into a file of 8 (max samples per pass).
import numpy as np
X=np.load('/work/xlp_inputs.npy')
np.save('/work/xlp8.npy',X[:8])
print(X[:8].shape)
