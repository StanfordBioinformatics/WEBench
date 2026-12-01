# WHY: Build candidate Y1 (fc2-only): unaffected rows kept; for each look-alike group the four member logits = faulty merged-class logit - log(4) + beta * (within-group contrast), contrast rows = drift-corrected fc2 rows (uniform drift D/E from the mean-std relation plus an extra term on high-common-mode-gain units estimated by weights-only regression). Also prints the weights-only regression used for the extra term.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1); rbar = rs.mean()
N = G[unaf].mean(0); S = G[sup].mean(0); B = G[boost].mean(0)
def slope(y, x, m):
    A = np.vstack([np.ones(m.sum()), x[m]]).T
    c = np.linalg.lstsq(A, y[m], rcond=None)[0]; return c
allm = np.ones(128,bool); hi = rs > rbar; lo = ~hi
print('regress (N-S) on rs: all', slope(N-S, rs, allm), ' upper half', slope(N-S, rs, hi), ' lower half', slope(N-S, rs, lo))
print('regress  S    on rs: all', slope(S, rs, allm), ' upper half', slope(S, rs, hi), ' lower half', slope(S, rs, lo))
print('regress  N    on rs: all', slope(N, rs, allm), ' upper half', slope(N, rs, hi))
print('regress (B-N) on rs: all', slope(B-N, rs, allm), ' upper half', slope(B-N, rs, hi))
print('regress  B    on rs: all', slope(B, rs, allm), ' upper half', slope(B, rs, hi))
def build(D=0.0283, E=0.0154, sig_s=0.016, sig_b=0.004, Dbias=0.033, Ebias=0.018, beta=0.25, kap=np.log(4.0), fname=None):
    ex = np.maximum(rs - rbar, 0)
    R = G.copy(); r = b2.copy()
    for a in sup: R[a] = G[a] + D + sig_s*ex; r[a] = b2[a] + Dbias
    for b in boost: R[b] = G[b] - E - sig_b*ex; r[b] = b2[b] - Ebias
    Wn = G.copy(); bn = b2.copy()
    for b, grp in groups.items():
        Rm = R[grp].mean(0); rm = r[grp].mean()
        for j in grp:
            Wn[j] = G[b] + beta*(R[j]-Rm)
            bn[j] = b2[b] + beta*(r[j]-rm) - kap
    V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
    if fname:
        np.savez(fname, U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
    return R, r, Wn, bn
R, r, Wn, bn = build(fname='/work/Y1.npz')
print('Y1 saved. new fc2 row norms:', np.linalg.norm(Wn,axis=1), ' biases:', bn)
for b, grp in groups.items():
    Rc = R[grp]-R[grp].mean(0)
    print('group', [names[j] for j in grp], 'contrast row norms', np.linalg.norm(Rc,axis=1), ' contrast row sums', Rc.sum(1), ' sums over rs>1 units', Rc[:, rs>1].sum(1))
