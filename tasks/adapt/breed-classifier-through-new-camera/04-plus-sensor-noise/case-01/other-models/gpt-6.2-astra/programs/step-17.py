# WHY: Decompose conv2 weights into spatial-average and spatial-difference components by input channel.
import numpy as np
a=W['conv2_w'].reshape(64,32,15)
f=(a.sum(2)**2).sum(0)/(15*(a*a).sum((0,2)))
print("spatial-DC shares by conv1 channel",np.round(f,3))
