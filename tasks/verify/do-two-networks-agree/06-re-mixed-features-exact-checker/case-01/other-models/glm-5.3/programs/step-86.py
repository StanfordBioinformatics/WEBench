# WHY: Combine the individually best coordinate offsets found (x5=0.54 base, x9=+0.3 gave -0.80, x1=-0.3 gave -0.72, x8/x14=-0.3 gave -0.33, x12=+0.3 gave -0.31, x11=-0.3 gave -0.27, x15=-0.3 gave -0.30). Build combinations seeking |D|>1.
import numpy as np
def P(**kw):
    p=np.zeros(16)
    for k,v in kw.items(): p[int(k[1:])]=v
    return p
b=np.array([
    P(x5=0.54,x9=0.3,x1=-0.3),
    P(x5=0.54,x9=0.3,x1=-0.3,x8=-0.3),
    P(x5=0.54,x9=0.3,x1=-0.3,x8=-0.3,x14=-0.3),
    P(x5=0.54,x9=0.3,x1=-0.3,x8=-0.3,x14=-0.3,x12=0.3),
    P(x5=0.54,x9=0.3,x1=-0.3,x8=-0.3,x14=-0.3,x12=0.3,x11=-0.3),
    P(x5=0.54,x9=0.3,x1=-0.3,x8=-0.3,x14=-0.3,x12=0.3,x11=-0.3,x15=-0.3),
    P(x5=0.54,x9=0.3,x1=-0.6),
    P(x5=0.54,x9=0.6,x1=-0.3),
])
np.save('/work/final1.npy',b)
print(np.round(b,2))
