# WHY: Compute source agreement between original and zero-noise camera images for synthetic images.
import numpy as np

pass3 = np.load('/work/pass_3.npz')
pass5 = np.load('/work/pass_5.npz')
source_p = pass3['source__outputs']
source_y0 = pass5['source__outputs']
cls_p = np.argmax(source_p, axis=1)
cls_y0 = np.argmax(source_y0, axis=1)
print("Source classes on p:", cls_p)
print("Source classes on y0:", cls_y0)
print("Agreement (zero noise):", np.mean(cls_p == cls_y0))

# Also compute agreement for the earlier simple test images (6 images)
pass1 = np.load('/work/pass_1.npz')
pass2 = np.load('/work/pass_2.npz')
source_ps = pass1['source__outputs']
source_ys = pass2['source__outputs']
cls_ps = np.argmax(source_ps, axis=1)
cls_ys = np.argmax(source_ys, axis=1)
print("Simple test - source on p:", cls_ps)
print("Simple test - source on y0:", cls_ys)
print("Simple test agreement:", np.mean(cls_ps == cls_ys))
