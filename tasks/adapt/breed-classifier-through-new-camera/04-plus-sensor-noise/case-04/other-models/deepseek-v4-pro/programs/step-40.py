# WHY: Compute the logit difference between source on original and source on noisy camera for diverse images.
import numpy as np

pass8 = np.load('/work/pass_8.npz')
source_p = pass8['source__outputs']  # (16,12)
pass9 = np.load('/work/pass_9.npz')
source_y = pass9['source__outputs']  # (16,12)

diff = source_y - source_p
mean_diff = np.mean(diff, axis=0)
std_diff = np.std(diff, axis=0)
print("Mean logit difference (y - p):", mean_diff)
print("Std logit difference:", std_diff)

# Check if classes change
cls_p = np.argmax(source_p, axis=1)
cls_y = np.argmax(source_y, axis=1)
print("Classes p:", cls_p)
print("Classes y:", cls_y)
print("Agreement:", np.mean(cls_p == cls_y))
