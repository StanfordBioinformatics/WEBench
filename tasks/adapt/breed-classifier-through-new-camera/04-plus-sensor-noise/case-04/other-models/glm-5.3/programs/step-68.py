# WHY: Tally agreement (cand7_breed vs source, pass 18 vs 17) and check whether the source recognizes my synthetic breed photos' intended classes (prior realism check). Comparing already-built candidates is allowed.
import numpy as np
src = np.load('/work/pass_17.npz')['source__outputs']; sa = np.argmax(src,1)
out = np.load('/work/pass_18.npz')['cand7_breed__outputs']; ca = np.argmax(out,1)
print('breed set: cand7_breed vs source agreement %d/16' % int((sa==ca).sum()))
labs = np.load('/work/breed_labels.npy')
print('intended labels:', labs.tolist())
print('source argmax :', sa.tolist())
print('source == intended: %d/16' % int((sa==labs).sum()))
