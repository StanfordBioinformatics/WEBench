# WHY: Time is short. The best single point so far is x5=0.54 (D=-0.663). Probe it combined with each other coordinate to find |D|>1. Prepare 4 batches of 8 points.
import numpy as np
def ax(i,v):
    p=np.zeros(16); p[i]=v; return p
base=ax(5,0.54)
b1=np.array([base+ax(j,0.3) for j in range(0,7)]+[base+ax(0,0.6)])
b2=np.array([base+ax(j,0.3) for j in range(7,15)])
b3=np.array([base+ax(j,-0.3) for j in range(0,7)]+[base+ax(1,-0.6)])
b4=np.array([base+ax(j,-0.3) for j in range(8,16)])
for nm,b in [('q1',b1),('q2',b2),('q3',b3),('q4',b4)]:
    np.save(f'/work/{nm}.npy', b)
print('saved')
