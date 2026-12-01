# WHY: Analyse the systematic class shift seen in EXECUTE results: compare its pattern across conditions (gamma-free diagnostic, tone-only diagnostic, blur-only, the two candidates) to identify which camera stage causes it. Only EXECUTE outputs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
def cen(e): return e-e.mean(1,keepdims=True)
s0, s1, s2, s3 = ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')
rows = {
 'vm batch0': cen(ld(12,'cand2_vm')-s0).mean(0), 'vm batch1': cen(ld(14,'cand2_vm')-s1).mean(0), 'vm batch2': cen(ld(24,'cand2_vm')-s2).mean(0), 'vm batch3': cen(ld(27,'cand2_vm')-s3).mean(0),
 'vmKr batch0': cen(ld(21,'cand6_vmKr')-s0).mean(0), 'vmKr batch1': cen(ld(20,'cand6_vmKr')-s1).mean(0), 'vmKr batch2': cen(ld(23,'cand6_vmKr')-s2).mean(0), 'vmKr batch3': cen(ld(26,'cand6_vmKr')-s3).mean(0),
 'no-gamma vm b0 (old num.)': cen(ld(9,'diag_lin_vm')-s0).mean(0), 'no-gamma vm b1': cen(ld(16,'diag2_lin_vm')-s1).mean(0),
 'blur-only lmmse b0': cen(ld(5,'diag_lin_nonoise')-s0).mean(0), 'blur-only lmmse b1': cen(ld(15,'diag_lin_nonoise')-s1).mean(0),
 'tone-only (source) b1': cen(ld(17,'source')-s1).mean(0),
 'vm noise-free cam b0 (old)': cen(ld(8,'cand_vm')-s0).mean(0),
}
print("%-28s %s" % ("class:", np.arange(12)))
for k,v in rows.items(): print("%-28s %s  rms %.2f" % (k, v, np.sqrt((v**2).mean())))
names = list(rows.keys()); Mx = np.array([rows[k] for k in names])
C = np.corrcoef(Mx)
print("correlation of class-shift patterns:")
for i,k in enumerate(names): print("%-28s %s" % (k, C[i]))
# logit gain per candidate over 64 images
S = np.concatenate([cen(s) for s in (s0,s1,s2,s3)])
for nm, outs in {'vm': [ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')], 'vmKr': [ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')]}.items():
    O = np.concatenate([cen(o) for o in outs])
    print("%s: logit gain %.3f ; predicted-class histogram of source %s ; of candidate %s" % (nm, (S*O).sum()/(S*S).sum(), np.bincount(S.argmax(1), minlength=12), np.bincount(O.argmax(1), minlength=12)))
