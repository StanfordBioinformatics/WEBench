# WHY: Tally cand8_avg agreement over the full 48-image diverse eval set (passes 20-22 source vs passes 23-25 candidate). Comparing already-built candidates is allowed.
import numpy as np
sa = np.concatenate([np.argmax(np.load('/work/pass_%d.npz'%p)['source__outputs'],1) for p in (20,21,22)])
ca = np.concatenate([np.argmax(np.load('/work/pass_%d.npz'%p)['cand8_avg__outputs'],1) for p in (23,24,25)])
agree = (sa==ca)
print('cand8_avg on 48 diverse images: %d/48 (%.1f%%)' % (agree.sum(), 100*agree.mean()))
print('disagreements at idx:', np.where(~agree)[0].tolist())
src_all = np.concatenate([np.load('/work/pass_%d.npz'%p)['source__outputs'] for p in (20,21,22)])
marg = np.sort(src_all,1)[:,::-1]
print('source margins at disagreements:', [round(float(marg[i,0]-marg[i,1]),3) for i in np.where(~agree)[0]])
print('source margins overall: median %.3f, <0.5: %d/48' % (np.median(marg[:,0]-marg[:,1]), int(((marg[:,0]-marg[:,1])<0.5).sum())))
