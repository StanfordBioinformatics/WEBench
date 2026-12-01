# WHY: write the midpoint design H (average of the M2dR and U2dR x_v-space filters, mean-preserving bias recomputed) and prepare the remaining validation inputs (standard photos 48-63, rough photos 16-31 already saved)
import numpy as np, sys
sys.path.insert(0,'/work')
import camlib3 as L
np.set_printoptions(precision=3, suppress=True, linewidth=220)
mdl = L.model(W); lin = L.linearise5(W, mdl)
qM, vRM = L.q_modes_unit(W, mdl, 2.0, lin['sR'])
w = np.asarray(W['conv1_w']).reshape(32,3,15)
wdc = np.repeat(w.mean(2, keepdims=True), 15, axis=2).reshape(32,45); wac = w.reshape(32,45) - wdc
N = np.diag(mdl['sn2'][mdl['chan']])
qU = np.zeros((32,45)); CRs = []
for o in range(32):
    CR = L.cov_R(mdl['CUU'], lin['sR'][o]); CRs.append(CR); CVV = mdl['CUU'] + CR + N
    for part in (wdc[o], wac[o]):
        qq = np.linalg.solve(CVV, mdl['CUP'] @ part); g = (qq @ mdl['CUP'] @ part)/(part @ mdl['CPP'] @ part)
        qU[o] += qq/g
qH = 0.5*(qM + qU)
vRH = np.array([qH[o] @ CRs[o] @ qH[o] for o in range(32)])
d = L.finish2(W, mdl, qH, lin, vE=vRH, delta_k=1.0)
L.save_cand(W, '/work/cand_H.npz', conv1_w=d['w'], conv1_b=d['b'])
print("H coherent gain", d['g']); print("H delta", d['delta'], "max|w|", np.abs(d['w']).max())
# consistency check of the saved finalists against this rebuild
a = np.load('/work/cand_M2dR.npz'); dM = L.finish2(W, mdl, qM, lin, vE=vRM, delta_k=1.0)
print("M2dR rebuild diff", np.abs(a['conv1_w']-dM['w']).max(), np.abs(a['conv1_b']-dM['b']).max())
import os
print([f for f in os.listdir('/work') if f.startswith('in_')])
