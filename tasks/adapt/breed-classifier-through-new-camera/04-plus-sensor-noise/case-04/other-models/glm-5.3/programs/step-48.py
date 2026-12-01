# WHY: Compare already-run candidates (cand3_r3, pass 11) against the source argmax on the fresh set; also tabulate all run candidates' agreement on both eval sets. Comparing already-built candidates is allowed; no new candidate is built here.
import numpy as np, glob
def agreement(passfile, srcref, key):
    src = np.load(srcref)['source__outputs']; sa = np.argmax(src,1)
    out = np.load(passfile)[key]; ca = np.argmax(out,1)
    return int((sa==ca).sum()), np.where(sa!=ca)[0].tolist()
print('set2 (fresh): cand3_r3', agreement('/work/pass_11.npz','/work/pass_8.npz','cand3_r3__outputs'))
# set1 agreements from earlier passes
src1 = np.load('/work/pass_3.npz')['source__outputs']; sa1 = np.argmax(src1,1)
for pf, key in [('/work/pass_4.npz','cand_l1.00_m__outputs'), ('/work/pass_6.npz','cand2_l0.50_m__outputs'), ('/work/pass_7.npz','cand2_l1.00_m__outputs')]:
    out = np.load(pf)[key]; ca = np.argmax(out,1)
    print('set1:', key, int((sa1==ca).sum()), '/16')
