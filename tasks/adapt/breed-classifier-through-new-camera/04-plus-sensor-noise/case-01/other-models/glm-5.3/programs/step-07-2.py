# WHY: Save a 4-image subset to test the EXECUTE output format with minimal output size.
import numpy as np
Xp = np.load('/work/probe_clean.npy')
np.save('/work/p_clean4.npy', Xp[:4])
print('saved')
