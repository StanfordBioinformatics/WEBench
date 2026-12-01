# WHY: Test the fc1 u-space support: under the fine-tune, dF1's u-space (row) support is
# span{w_3, w_9} plus a mean-like term, while healthy training pushes all 12 rows.
# The healthy fc1 (u-space) should have comparable energy along each of the 12 rows;
# the damaged fc1 should show an energy DEFICIT along the member rows' residual
# directions (rows 0,4,5,6,8,11 minus mean), consistent with suppression of those rows.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W2 = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; tgt=[3,9]
# orthonormal basis of the full u-space row span of W2 + mean
m = W2.mean(0)
B_all,_ = np.linalg.qr(np.hstack([W2.T, m[:,None]]))     # 128 x 13
# residual (centered) row directions
E = W2 - m
B_res,_ = np.linalg.qr(E.T)                              # 128 x 12
# u-space energies of F1 and b1
e_all  = np.linalg.norm(B_all.T@F1)**2
e_res  = np.linalg.norm(B_res.T@F1)**2
e_tot  = np.linalg.norm(F1)**2
print("||F1||_F^2 = %.2f ; u-space energy in row span+mean = %.2f (%.1f%%); in residual span = %.2f (%.1f%%)" % (
    e_tot, e_all, 100*e_all/e_tot, e_res, 100*e_res/e_tot))
print("||b1||^2 = %.3f ; energy in row span+mean = %.3f (%.1f%%)" % (
    np.linalg.norm(b1)**2, np.linalg.norm(B_all.T@b1)**2, 100*np.linalg.norm(B_all.T@b1)**2/np.linalg.norm(b1)**2))
# per-residual-row-direction u-space energy, members vs unaffected
Eh = E/np.linalg.norm(E,axis=1)[:,None]
Gam = F1.T@Eh.T   # 12 x 128: columns gamma_a
for a in range(12):
    print("  dir %2d (%s): ||gamma_a|| = %.4f" % (a, 'una' if a in una else ('mem' if a in mem else 'tgt'),
          np.linalg.norm(Gam[a])))
# same for b1
print("\nb1 along residual directions:")
for a in range(12):
    print("  dir %2d: b1.Eh_a = %.4f" % (a, b1@Eh[a]))
# is there a deficit along member rows? compare means
gmem = np.array([np.linalg.norm(Gam[a]) for a in mem])
guna  = np.array([np.linalg.norm(Gam[a]) for a in una])
print("\n||gamma|| members: mean %.4f (%s)" % (gmem.mean(), gmem.round(3)))
print("||gamma|| unaffected: mean %.4f (%s)" % (guna.mean(), guna.round(3)))
print("ratio mem/una = %.3f" % (gmem.mean()/guna.mean()))
# also total u-space energy outside span{w3,w9} for members' residual dirs
B39,_ = np.linalg.qr(np.hstack([W2[3][:,None]/np.linalg.norm(W2[3]), W2[9][:,None]/np.linalg.norm(W2[9])]))
for a in range(12):
    v = Eh[a] - B39@(B39.T@Eh[a])
    print("  residual dir %2d outside span{w3,w9}: norm %.4f ; F1-energy %.4f" % (a, np.linalg.norm(v), np.linalg.norm(F1.T@v)))
