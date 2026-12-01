# WHY: Inspect source top-2 margins on the hard set vs the normal sets, to judge whether hard-set disagreements are near the source's decision boundary (uninformative) or confident errors (concerning).
import numpy as np
for name, pf in [('set1','pass_3'), ('set2 (fresh)','pass_8'), ('hard','pass_14')]:
    src = np.load('/work/%s.npz'%pf)['source__outputs']
    srt = np.sort(src,1)[:, ::-1]
    margins = srt[:,0]-srt[:,1]
    print('%-12s source margins: median %.3f  min %.3f  <0.5: %d/16' % (name, np.median(margins), margins.min(), int((margins<0.5).sum())))
src = np.load('/work/pass_14.npz')['source__outputs']
srt = np.sort(src,1)[:,::-1]
ca = np.argmax(np.load('/work/pass_16.npz')['cand6_mix__outputs'],1)
sa = np.argmax(src,1)
for i in np.where(sa!=ca)[0]:
    print('hard idx %d: margin %.3f (src %d vs cand %d)' % (i, srt[i,0]-srt[i,1], sa[i], ca[i]))
