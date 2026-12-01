# WHY: The scans show the largest differences along x5 (−0.66 at x5=0.54) and x2 (−0.51 at x2=0.34), same sign. Probe combinations of these axis segments to seek |D|>1, plus a finer x5 scan.
import numpy as np
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
b1=np.array([
    ax(5,0.54)+ax(2,0.34),
    ax(5,0.54)+ax(2,0.42),
    ax(5,0.54)+ax(2,0.34)+ax(0,0.5),
    ax(5,0.58)+ax(2,0.34),
    ax(5,0.54)+ax(0,0.5),
    ax(5,0.62),
    ax(5,0.66),
    ax(5,0.50),
])
np.save('/work/cmb3.npy',b1)
b2=np.array([
    ax(5,0.54)+ax(2,0.34)+ax(0,0.5)+ax(10,0.3),
    ax(5,0.54)+ax(2,0.34)+ax(6,-0.2),
    ax(5,0.54)+ax(2,0.34)+ax(0,0.5)+ax(6,-0.2),
    ax(5,0.58)+ax(2,0.42),
    ax(5,0.62)+ax(2,0.34),
    ax(5,0.66)+ax(2,0.34),
    ax(5,0.54)+ax(2,0.30),
    ax(5,0.54)+ax(2,0.38),
])
np.save('/work/cmb4.npy',b2)
print('saved')
