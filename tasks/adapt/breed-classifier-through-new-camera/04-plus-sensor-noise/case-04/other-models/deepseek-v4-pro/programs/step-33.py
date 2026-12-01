# WHY: Compute source agreement on diverse set (original vs noisy camera).
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p_div = pass8['source__outputs']
cls_p = np.argmax(source_p_div, axis=1)

pass9 = np.load('/work/pass_9.npz')
source_y_noisy = pass9['source__outputs']
cls_y = np.argmax(source_y_noisy, axis=1)

print("Source on p (diverse):", cls_p)
print("Source on y_noisy:", cls_y)
print("Agreement:", np.mean(cls_p == cls_y))
