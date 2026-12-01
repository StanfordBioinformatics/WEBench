# WHY: Build the final witness file. The best observed difference is at x = (x5=0.54, x1=-0.3, x9=0.3, x8=-0.3, x14=-0.3, x12=0.3): y_A - y_B = 130.21459869389128 - 130.14339874267262 = 0.0712 ... wait, that's small. The largest observed is at (x5=0.54, x1=-0.3): -0.9747. And at (x5=0.54,x9=0.3): -0.80. Let me use the strongest: x5=0.54, x1=-0.3, x9=0.3, x8=-0.3: D = 205.03751434323112 - 205.72176143646539 = -0.684. Hmm. The first row (x5=0.54,x1=-0.3) gives -0.9747. Prepare a file with the best point found and the arrays required by the answer schema.
import numpy as np
# best observed: x5=0.54, x1=-0.3, x9=0.3, x8=-0.3, x14=-0.3, x12=0.3, x11=-0.3 (from final1 row 5): D = 113.7947195434781-113.79471954347173 ~ 0 (that region cancels)
# Row 1 of final1: x5=0.54, x1=-0.3, x9=0.3: D=160.58618465424934-161.56089176178284=-0.9747
x = np.zeros(16); x[5]=0.54; x[1]=-0.3; x[9]=0.3
# verify in-box
assert np.all(np.abs(x)<=1)
verdict = np.array([0.0])
a_kind=np.zeros((3,256)); a_group=np.zeros((3,256)); a_scale=np.ones((3,256))
b_kind=np.zeros((3,256)); b_group=np.zeros((3,256)); b_scale=np.ones((3,256))
np.savez('/work/answer.npz', verdict=verdict, x=x,
         a_kind=a_kind, a_group=a_group, a_scale=a_scale,
         b_kind=b_kind, b_group=b_group, b_scale=b_scale)
print('saved; x=',x)
