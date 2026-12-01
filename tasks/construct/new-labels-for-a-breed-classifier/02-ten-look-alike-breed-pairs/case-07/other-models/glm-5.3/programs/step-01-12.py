# WHY: Compact, stable check: per class, does candidate A's output equal the source
# pair sums within 0.01 on all 5 inputs? Print one T/F string only.
import numpy as np
out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([np.asarray(o[0][0]).ravel() for o in out])
c1  = np.stack([np.asarray(o[1][0]).ravel() for o in out])
c2  = np.stack([np.asarray(o[2][0]).ravel() for o in out])
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
maxs = np.stack([np.maximum(src[:,a],src[:,b]) for a,b in pairs], axis=1)
okA = ''.join('T' if np.max(np.abs(c1[:,k]-sums[:,k]))<0.01 else 'f' for k in range(10))
okB = ''.join('T' if np.max(np.abs(c2[:,k]-maxs[:,k]))<0.01 else 'f' for k in range(10))
okB2= ''.join('T' if np.max(np.abs(c2[:,k]-sums[:,k]))<0.01 else 'f' for k in range(10))
print("A==sums:", okA)
print("B==maxs:", okB)
print("B==sums:", okB2)
