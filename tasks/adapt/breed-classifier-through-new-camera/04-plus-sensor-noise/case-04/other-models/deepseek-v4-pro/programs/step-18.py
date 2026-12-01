# WHY: Compare source predictions on original vs camera images (with zero noise) to see how much the camera changes the class.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
pass2 = np.load('/work/pass_2.npz')

source_on_p = pass1['source__outputs']  # (6,12)
source_on_y = pass2['source__outputs']  # (6,12)

print("Source on p classes:", np.argmax(source_on_p, axis=1))
print("Source on y classes:", np.argmax(source_on_y, axis=1))
print("Agreement:", np.mean(np.argmax(source_on_p, axis=1) == np.argmax(source_on_y, axis=1)))
