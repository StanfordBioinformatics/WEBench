# WHY: Build two more read-out candidates for EXECUTE: (a) g-readout: 12 units of fc1 are reprogrammed (rank-12 fc1 edit) to output linear functionals of the trunk feature g (uniform direction and fc1's top right singular directions), fc2 reads them out; (b) hidden read-out #2: sums of hidden activity over each class's top-quartile "detector" units (suppressed rows taken after out-of-subspace removal).
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
# (a) g read-out
sgn = np.sign(Vt[:11]@one); Vn = Vt[:11]*sgn[:, None]
Fg = np.vstack([one, Vn])                         # 12 functionals: ones-hat, v0..v10 (sign-normalised to positive sum)
units = np.arange(12)                             # reprogram hidden units 0..11
c0 = 100.0
U1 = np.zeros((128, 12)); U1[units, np.arange(12)] = 1.0
V1 = np.hstack([Fg - fc1_w[units], (c0 - fc1_b[units])[:, None]])
Wn = np.zeros((12, 128)); Wn[np.arange(12), units] = 1.0
V2 = np.hstack([Wn - fc2_w, (-c0 - fc2_b)[:, None]])
np.savez('/work/cand_greadout.npz', U1=U1, V1=V1, U2=np.eye(12), V2=V2)
np.save('/work/greadout_F.npy', Fg); np.save('/work/greadout_sgn.npy', sgn)
# (b) hidden read-out #2
P9 = U[:, :9]; Win9 = (fc2_w@P9)@P9.T
rows = fc2_w.copy(); rows[sup] = Win9[sup]
top = {c: set(np.argsort(-rows[c])[:32].tolist()) for c in range(12)}
sets = [top[5], top[9], top[11], top[8], top[10], top[2], top[3], top[6], top[3] & top[8], top[6] & (top[5] | top[9]), top[0], top[7]]
F2 = np.zeros((12, 128))
for i, s in enumerate(sets): F2[i, sorted(s)] = 1.0
print("set sizes [TopPyr,TopSam,TopWhe,TopRBl,TopSph,TopBom,TopBSH,TopHav,BSH&RBl,Hav&(Pyr|Sam),TopAby,TopMCo]:", F2.sum(1).astype(int))
print("overlap counts between top-32 sets (rows/cols in class order):")
ov = np.array([[len(top[i] & top[j]) for j in range(12)] for i in range(12)]); print(ov)
V2b = np.hstack([F2 - fc2_w, (0 - fc2_b)[:, None]])
np.savez('/work/cand_readout2.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2b)
np.save('/work/readout2_F.npy', F2)
print("mean of row i over top set of class j (x100), rows: suppressed after out-of-subspace removal, others as given:")
D = np.array([[rows[i, sorted(top[j])].mean() for j in range(12)] for i in range(12)]); print(np.round(100*D, 1))
print("same with raw faulty rows for all:")
D0 = np.array([[fc2_w[i, sorted(top[j])].mean() for j in range(12)] for i in range(12)]); print(np.round(100*D0, 1))
