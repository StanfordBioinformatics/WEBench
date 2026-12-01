# WHY: Characterize conv1's DC, opponent-color and spatial filters, and their coupling to conv2.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=140)
w=W['conv1_w']
s=w.sum(axis=(2,3))
m=w.sum(1)
for i in range(len(w)):
    print(i, 'b',round(W['conv1_b'][i],2),'rgbDC',s[i], 'L2',round(np.linalg.norm(w[i]),2),'next',round(np.linalg.norm(W['conv2_w'][:,i]),3))
    print(m[i])
