# WHY: Debug conv layer shapes to write the adjoint correctly.
import numpy as np
for n in ['conv1_w','conv2_w','conv3_w','conv4_w','conv5_w','conv6_w']:
    print(n, np.asarray(W[n]).shape)
