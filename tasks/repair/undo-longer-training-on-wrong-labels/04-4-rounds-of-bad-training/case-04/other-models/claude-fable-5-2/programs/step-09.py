# WHY: Build packed diagnostic candidates (fc2-only edits, designs fixed from weights): N1 = [suppressed rows with out-of-subspace part removed (k=9) | rank-2 fault-pattern removal], N2 = [quantile-matched suppressed rows | out-of-subspace removal with k=12], N3 = [uniform-direction-only restore | target-row variants | two hidden statistics]. Their logits on the probes show how many logits each restoration returns.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
fc1_w = np.asarray(W['fc1_w']); fc1_b = np.asarray(W['fc1_b']); fc2_w = np.asarray(W['fc2_w']); fc2_b = np.asarray(W['fc2_b'])
sup = [2,8,10,5,9,11]; una = [0,1,4,7]; boo = [3,6]
U, S, Vt = np.linalg.svd(fc1_w); one = np.ones(128)/np.sqrt(128)
def parts(k):
    P = U[:, :k]; Win = (fc2_w@P)@P.T; return P, Win, fc2_w - Win
P9, Win9, R9 = parts(9); P12, Win12, R12 = parts(12)
_, s_, vt_ = np.linalg.svd(R9[sup], full_matrices=False); phi = vt_[0]*np.sign(vt_[0].sum()); psi = vt_[1]
e = one - P9@(P9.T@one); e /= np.linalg.norm(e)
pooled = np.sort(fc2_w[una].ravel())
def qm(row):
    r = np.argsort(np.argsort(row)); q = (r + 0.5)/len(row); return np.quantile(pooled, q)
rows_Z9 = Win9[sup]
rows_R2 = fc2_w[sup] - np.outer(R9[sup]@phi, phi) - np.outer(R9[sup]@psi, psi)
rows_QM = np.array([qm(fc2_w[c]) for c in sup])
rows_Z12 = Win12[sup]
rows_E = fc2_w[sup] - np.outer(fc2_w[sup]@e, e)
print("row means: faulty", fc2_w[sup].mean(1), "\n Z9", rows_Z9.mean(1), "\n R2", rows_R2.mean(1), "\n QM", rows_QM.mean(1), "\n Z12", rows_Z12.mean(1), "\n E", rows_E.mean(1))
print("norm of change: Z9", np.linalg.norm(rows_Z9-fc2_w[sup],axis=1), "R2", np.linalg.norm(rows_R2-fc2_w[sup],axis=1), "QM", np.linalg.norm(rows_QM-fc2_w[sup],axis=1), "E", np.linalg.norm(rows_E-fc2_w[sup],axis=1))
def cs(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)
print("cos between change vectors Z9 vs R2:", [round(cs(rows_Z9[i]-fc2_w[sup][i], rows_R2[i]-fc2_w[sup][i]),2) for i in range(6)], " Z9 vs QM:", [round(cs(rows_Z9[i]-fc2_w[sup][i], rows_QM[i]-fc2_w[sup][i]),2) for i in range(6)])
def save(name, rows, biases):
    Wn = np.array(rows); bn = np.array(biases)
    V2 = np.hstack([Wn - fc2_w, (bn - fc2_b)[:, None]])
    np.savez('/work/'+name+'.npz', U1=np.zeros((128,12)), V1=np.zeros((12,129)), U2=np.eye(12), V2=V2)
bs = fc2_b[sup]
save('N1', np.vstack([rows_Z9, rows_R2]), np.concatenate([bs, bs]))
save('N2', np.vstack([rows_QM, rows_Z12]), np.concatenate([bs, bs]))
bsh_qm = qm(fc2_w[3]); hav_qm = qm(fc2_w[6])
rowsN3 = np.vstack([rows_E, bsh_qm, hav_qm, fc2_w[3]-0.05, fc2_w[6]-0.02, e, psi])
save('N3', rowsN3, np.concatenate([bs, [fc2_b[3], fc2_b[6], fc2_b[3], fc2_b[6], 0, 0]]))
print("BSH qm change: mean %.4f, on units with w3>0.07: %.4f ; Hav qm change mean %.4f" % ((bsh_qm-fc2_w[3]).mean(), (bsh_qm-fc2_w[3])[fc2_w[3]>0.07].mean(), (hav_qm-fc2_w[6]).mean()))
np.save('/work/probes8b.npy', np.load('/work/probes16.npy')[8:])
print("saved N1,N2,N3; e mean entry %.4f, e.one %.3f, phi.e %.3f" % (e.mean(), e@one, phi@e))
