# WHY: Rebuild candidate A (member-row restoration for fc2, fc1 untouched) and write
# it to /work/answer.npz with in-line verification that the saved U2/V2 are correct
# (U2 = I, V2 = the 12x129 delta so that fc2_new = fc2 + U2@V2 exactly).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
W2 = D['fc2_w']; b2 = D['fc2_b']
R = np.hstack([W2, b2[:,None]])
una=[1,2,7,10]; mem=[0,4,5,6,8,11]
c = R.mean(0)
E = R - c
nE = np.linalg.norm(E, axis=1)
lamU = np.median(nE[una])
delta = np.zeros_like(R)
print("lambda (median unaffected residual norm) = %.4f" % lamU)
for b in mem:
    eps = nE[b]/lamU
    scale = max(1.0/eps - 1.0, 0.0)
    delta[b] = (scale-1.0)*E[b]
    print("member %2d: |E|=%.4f eps=%.3f scale=%.3f |delta|=%.4f" % (b, nE[b], eps, scale, np.linalg.norm(delta[b])))
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U2 = np.eye(12); V2 = delta
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
A = np.load('/work/answer.npz')
print("verified U2 == I:", np.allclose(A['U2'], np.eye(12)))
print("verified V2 == delta:", np.allclose(A['V2'], delta))
print("V2 row norms:", [round(float(np.linalg.norm(A['V2'][i])),3) for i in range(12)])
print("max|V2| =", np.abs(A['V2']).max())
