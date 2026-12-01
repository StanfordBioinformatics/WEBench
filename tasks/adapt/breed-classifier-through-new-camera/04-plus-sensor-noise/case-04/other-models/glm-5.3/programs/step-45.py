# WHY: Compare the two already-run candidates (l1.00_m, l1.00_v) against the source on the fresh set; inspect margins of disagreements. Comparing already-built candidates is allowed.
import numpy as np
src = np.load('/work/pass_8.npz')['source__outputs']
sa = np.argmax(src,1)
for name in ['cand2_l1.00_m','cand2_l1.00_v']:
    cand = np.load('/work/%s.npz' % name.replace('__outputs',''))
    pass_file = {'cand2_l1.00_m':'pass_9','cand2_l1.00_v':'pass_10'}[name]
    out = np.load('/work/%s.npz' % pass_file)[name+'__outputs']
    ca = np.argmax(out,1)
    agree = (sa==ca)
    print(name, 'agreement %d/16' % agree.sum(), 'disagree idx', np.where(~agree)[0].tolist())
    for i in np.where(~agree)[0]:
        srt = np.sort(src[i])[::-1]
        print('   idx %d: source top2 margin %.3f, src cls %d, cand cls %d' % (i, srt[0]-srt[1], sa[i], ca[i]))
