# WHY: (rerun with the print bug fixed) Weights-only check of the within-group mechanism: loading of each group row on its group's common read-out direction (mean of the four group rows inside fc1's learned left subspace), for both groups, plus a read-out candidate measuring hidden activity along these directions.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
names = ['Aby','Ben','Bom','BSH','Mau','Pyr','Hav','MCo','RBl','Sam','Sph','Whe']
bp = np.load('/work/build_parts.npz'); W2a = bp['W2a']; W2n = bp['W2n']; e = bp['e']; p = bp['p']
U, S, Vt = np.linalg.svd(fc1_w); P9 = U[:, :9]; one = np.ones(128)/np.sqrt(128)
groups = {'A': [3,2,8,10], 'B': [6,5,9,11]}
una = [0,1,4,7]
dirs = {}
for g, mem in groups.items():
    for label, rows in (('C1 rows', W2a), ('target as given', W2n)):
        Win = (rows[mem]@P9)@P9.T
        m = Win.mean(0); mh = m/np.linalg.norm(m)
        lam = rows[mem]@mh
        print("group", g, "(", label, "): |mean in-subspace row| %.3f" % np.linalg.norm(m), "loadings [target, src, src, src] =", lam, "mean %.3f" % lam.mean(), "unaffected loadings:", rows[una]@mh, "cos(dir, ones) %.3f" % (mh@one))
        if label == 'C1 rows': dirs[g] = mh
    Ws = (W2a[mem[1:]]@P9)@P9.T; ms = Ws.mean(0); msh = ms/np.linalg.norm(ms)
    print("   sources-only common direction: loadings [target, src, src, src] =", W2a[mem]@msh, "unaffected:", W2a[una]@msh, "cos with 4-row direction %.3f" % (msh@dirs[g]))
    dirs[g+'s'] = msh
print("cos(dirA, dirB) = %.3f ; cos(dirA,u2)=%.3f cos(dirB,u0)=%.3f" % (dirs['A']@dirs['B'], abs(dirs['A']@U[:,2]), abs(dirs['B']@U[:,0])))
for g, mem in groups.items():
    print("group", g, "coords on u0..u8 (C1 rows):"); print(W2a[mem]@P9)
F = np.vstack([dirs['A'], dirs['B'], dirs['As'], dirs['Bs'], P9[:,0], P9[:,2], p, e, P9[:,5], P9[:,7], P9[:,3], P9[:,4]])
V2 = np.hstack([F - fc2_w, (0 - fc2_b)[:, None]])
np.savez('/work/cand_readout3.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
np.savez('/work/group_dirs.npz', A=dirs['A'], B=dirs['B'], As=dirs['As'], Bs=dirs['Bs'])
print("saved readout3: rows = [dirA, dirB, dirA(src only), dirB(src only), u0, u2, p, e, u5, u7, u3, u4] (raw SVD signs)")
