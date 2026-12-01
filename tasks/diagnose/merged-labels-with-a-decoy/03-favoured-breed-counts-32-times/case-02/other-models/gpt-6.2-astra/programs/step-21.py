# WHY: Partial out fc1 class-selective weight modes before measuring the dependence of its row mean on each output row.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; d=W['fc1_b']; X=F.T-F.T.mean(0)
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
B=W['conv6_w'].reshape(128,-1)
B/=np.linalg.norm(B,axis=1,keepdims=True) if B.flags.writeable else 1. # read-only may reject; use separate normalized copy instead
