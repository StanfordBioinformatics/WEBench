# WHY: Build two measurement candidates (run only through EXECUTE): M_h exposes 12 linear functionals of the hidden vector h (fc2 replaced, fc1 untouched); M_g hijacks 12 hidden units with a large rank-12 fc1 edit so the logits equal 12 linear functionals of the trunk feature g (sum of g, pattern-weighted sums, signed pre-activations of selected units). These give activity scales needed to translate weight drifts into logit effects.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
e = np.load('/work/est1.npz'); Gh=e['Gh']; rs=e['rs']; v=e['v']
fc2aug = np.hstack([G, b2[:,None]])
sup = [0,5,6,4,8,11]
# ---- M_h
Wm = np.zeros((12,128))
Wm[0] = 1.0
Wm[1] = (rs > 1).astype(float)
Wm[2] = (rs < -1).astype(float)
for m,a in enumerate(sup):
    Wm[3+m] = np.maximum(Gh[a], 0)
Wm[9] = np.maximum(Gh[3],0); Wm[10] = np.maximum(Gh[9],0); Wm[11] = np.maximum(Gh[1],0)
new = np.hstack([Wm, np.zeros((12,1))])
np.savez('/work/M_h.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=new - fc2aug)
print('M_h: n units rs>1: %d, rs<-1: %d ; sums of relu votes per row:' % ((rs>1).sum(), (rs<-1).sum()), Wm[3:].sum(1))
# ---- M_g
mult = 1e4; B = 200.0
units = []
for a in sup + [3, 9, 1]:
    k = int(np.argmax(Gh[a])); units.append(k)
print('selected units (top vote for Birman,Persian,Ragdoll,Havan,Samoyed,Wheaten,GrPyr,Siamese,Bombay):', units)
for k in units: print('  unit %3d rs %.2f b1 %.3f votes' % (k, rs[k], b1[k]), Gh[:,k])
V1 = np.zeros((12,129))
V1[0,:128] = 1.0
V1[1,:128] = v*128
V1[2,:128] = (v > np.median(v)).astype(float)
for m,k in enumerate(units):
    V1[3+m,:128] = F[k]; V1[3+m,128] = b1[k]
V1[:,128] += B
hij = list(range(12))
U1 = np.zeros((128,12))
for m in range(12): U1[hij[m], m] = mult
new2 = np.zeros((12,129))
for m in range(12):
    new2[m, hij[m]] = 1.0/mult
    new2[m, 128] = -B
np.savez('/work/M_g.npz', U1=U1, V1=V1, U2=np.eye(12), V2=new2 - fc2aug)
np.save('/work/M_g_units.npy', np.array(units))
print('saved M_h, M_g ; max abs entries', np.abs(U1).max(), np.abs(V1).max(), np.abs(new2-fc2aug).max())
