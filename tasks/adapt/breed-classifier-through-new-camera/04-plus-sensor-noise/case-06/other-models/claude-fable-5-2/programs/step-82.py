# WHY: final comparison of the two pre-built finalists on all 80 synthetic photographs (EXECUTE results) with a pre-stated decision rule, then write /work/answer.npz from the chosen candidate
import numpy as np, shutil
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def out(i):
    d = np.load('/work/pass_%d.npz' % i); return d[d.files[0]]
def cen(d): return d - d.mean(1, keepdims=True)
sets = {'first(0-15)': dict(src=1, M=26, N=41), 'fresh(16-31)': dict(src=18, M=27, N=42), 'third(32-47)': dict(src=30, M=31, N=44), 'fourth(48-63)': dict(src=37, M=38, N=45), 'rough(0-15)': dict(src=33, M=34, N=46)}
tot = {'M': [0, []], 'N': [0, []]}
for nm, s in sets.items():
    sr = out(s['src']); top = sr.argmax(1); line = "%-14s" % nm
    for k in ('M', 'N'):
        o = out(s[k]); ag = (o.argmax(1) == top); e = cen(o - sr)
        tot[k][0] += int(ag.sum()); tot[k][1].append(e)
        line += "  %s: %2d/16 rms %.3f" % ('M2dR' if k == 'M' else 'Mn', ag.sum(), np.sqrt((e**2).mean()))
    line += "  | rms(Mn - M2dR outputs) %.3f, same argmax %d/16" % (np.sqrt(((out(s['N'])-out(s['M']))**2).mean()), (out(s['N']).argmax(1)==out(s['M']).argmax(1)).sum())
    print(line)
aM, aN = tot['M'][0], tot['N'][0]
rM = np.sqrt((np.concatenate(tot['M'][1])**2).mean()); rN = np.sqrt((np.concatenate(tot['N'][1])**2).mean())
print("TOTAL M2dR: %d/80 (%.1f%%) rms %.3f | Mn: %d/80 (%.1f%%) rms %.3f" % (aM, 100*aM/80, rM, aN, 100*aN/80, rN))
choose_N = (aN >= aM - 1) and (rN <= 1.01*rM)
chosen = '/work/cand_Mn.npz' if choose_N else '/work/cand_M2dR.npz'
shutil.copy(chosen, '/work/answer.npz')
z = np.load('/work/answer.npz'); c = np.load(chosen)
names = ['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b','conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b','attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
assert sorted(z.files) == sorted(names) and all(np.array_equal(z[k], c[k]) for k in names)
assert all(z[k].dtype == np.float64 and np.isfinite(z[k]).all() and np.abs(z[k]).max() <= 1e6 for k in names)
changed = [k for k in names if not np.array_equal(z[k], np.asarray(W[k], dtype=np.float64))]
print("chosen:", chosen, "| arrays that differ from the source:", changed, "| shapes ok:", all(z[k].shape == np.asarray(W[k]).shape for k in names), "| max|conv1_w| %.3f" % np.abs(z['conv1_w']).max())
