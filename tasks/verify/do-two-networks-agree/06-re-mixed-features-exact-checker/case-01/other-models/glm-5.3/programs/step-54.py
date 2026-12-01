# WHY: Axis scans showed D is nonzero along +x2, +x5, -x6, +x10 (and +x0 at 0.5). Probe combinations of these hot coordinates at the magnitudes that individually maximized |D|, to find a point with |y_A - y_B| > 1.
import numpy as np
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
pts=np.array([
    ax(2,0.4)+ax(5,0.4),
    ax(2,0.4)+ax(5,0.4)+ax(6,-0.4),
    ax(2,0.4)+ax(5,0.4)+ax(6,-0.4)+ax(10,0.3),
    ax(2,0.5)+ax(5,0.5),
    ax(2,0.6)+ax(5,0.6),
    ax(0,0.5)+ax(2,0.4)+ax(5,0.4),
    ax(2,0.4)+ax(5,0.4)+ax(10,0.3),
    ax(5,0.45),
])
np.save('/work/combo1.npy', pts)
print(pts)
