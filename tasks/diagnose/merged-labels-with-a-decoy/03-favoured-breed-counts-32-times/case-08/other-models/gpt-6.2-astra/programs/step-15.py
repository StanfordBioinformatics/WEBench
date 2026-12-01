# WHY: Compare incoming/outgoing weight couplings by hidden-unit specialization, as an approximate check for transfer from peer breeds.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
v=W['fc2_w'].T; v=v-v.mean(0)
A=W['fc1_w']; B=W['conv6_w'].reshape(128,-1)
B/=np.linalg.norm(B,axis=1)[:,None] if B.flags.writeable else 1.
