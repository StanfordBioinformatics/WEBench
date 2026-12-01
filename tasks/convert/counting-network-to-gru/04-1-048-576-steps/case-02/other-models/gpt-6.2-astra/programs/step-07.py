# WHY: Measure output discrepancies from the saved EXECUTE pass only.
import numpy as np
a=np.load('/work/pass_1.npz')
diff=a['answer__outputs']-a['source__outputs']
print('max by output:',np.abs(diff).max(axis=(0,1)))
print('overall maximum:',np.abs(diff).max(),'RMS:',np.sqrt(np.mean(diff**2)))
