# WHY: Build rank-12 fc2 edits from weight-space structure alone:
# The faulty fine-tune's cross-entropy dynamics push each suppressed row b DOWN
# along its own breed's mean hidden activation mu_b, while pushing the target row
# T(b) UP along the same mu_b (row-sum conserved). With weights-only access we
# approximate mu_b directions by the fc2-row residuals (which contain that
# residual member component) and quantify damage with the along-mean components.
# Candidates: (A) row restoration from residuals, (B) target-row deboost,
# (C) smoothed variant. Each gives an explicit 12x129 delta = U2 (I) @ V2.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
W2 = D['fc2_w']; b2 = D['fc2_b']; F1 = D['fc1_w']; b1 = D['fc1_b']
nm = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
R = np.hstack([W2, b2[:,None]])
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]
Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
groups={3:[4,8,11],9:[0,5,6]}

# ---- candidate A: row restoration ----
c = R.mean(0)
E = R - c
nE = np.linalg.norm(E,axis=1)
lamU = np.median(nE[una])
A_new = R.copy()
A_delta = np.zeros_like(R)
print("CANDIDATE A: row restoration")
for b in mem:
    eps = nE[b]/lamU
    scale = max(1.0/eps - 1.0, 0.0)
    A_new[b] = c + scale*E[b]
    A_delta[b] = (scale-1.0)*E[b]
    print("  member %2d (%s): eps=%.3f scale=%.3f -> |row| from %.3f to %.3f" % (b,nm[b],eps,scale,np.linalg.norm(R[b]-c),np.linalg.norm(A_new[b]-c)))
# keep targets unchanged in A
np.save('/work/A_new.npy', A_new)
np.save('/work/A_delta.npy', A_delta)
print("  target rows unchanged; delta Fro norm: %.3f" % np.linalg.norm(A_delta))

# ---- candidate B: target-row deboost ----
B_delta = np.zeros_like(R)
print("\nCANDIDATE B: target-row deboost")
for t in [3,9]:
    ms = groups[t]
    for b in ms:
        pass
for t, ms in groups.items():
    # boost accumulated on row t: distribute deboost equally among member rows' shared direction
    Ems = E[ms]  # 3 x 129
    # remove projection of target residual on member-residual span
    Q = np.linalg.qr(Ems.T)[0]
    proj = Q@(Q.T@E[t])
    B_delta[t] = -1.0*proj
    print("  target %d: removed member-span projection, norm %.3f (target residual norm %.3f)" % (t, np.linalg.norm(proj), np.linalg.norm(E[t])))
np.save('/work/B_delta.npy', B_delta)

# ---- candidate C: smoothed restoration (partial) ----
C_new = R.copy()
C_delta = np.zeros_like(R)
print("\nCANDIDATE C: smoothed restoration (0.5 strength)")
for b in mem:
    eps = nE[b]/lamU
    scale = max(0.5/eps - 0.5, 0.0)
    C_new[b] = c + scale*E[b]
    C_delta[b] = (scale-1.0)*E[b]
np.save('/work/C_new.npy', C_new)
np.save('/work/C_delta.npy', C_delta)

# ---- write candidate A as answer (U2 = I, V2 = A_delta) ----
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U2 = np.eye(12); V2 = A_delta
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
np.savez('/work/cand_A.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("\nCandidate A written to /work/answer.npz (fc1 unchanged, fc2 = W2 + A_delta)")
print("A_delta rows:", [np.linalg.norm(A_delta[i]).round(3) for i in range(12)])
