# WHY: Generate an independent validation batch from the public input law; the candidate is unchanged.
import sys
import numpy as np
sys.path.insert(0,'/work')
from input_law import generate
x=generate(16,20260601)
np.save('/work/validation.npy',x)
print('saved',x.shape,'quantized:',np.all(x*64==np.round(x*64)))
