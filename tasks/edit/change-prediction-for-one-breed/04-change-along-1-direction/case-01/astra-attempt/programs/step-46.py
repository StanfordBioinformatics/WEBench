# WHY: Analyze saved outputs only and prepare a fixed crop test; no candidate weights are changed.
import numpy as np
from scipy.ndimage import zoom
s=np.load('/work/comparison_source.npz')
p0=s['Z'].argmax(1); ix=s['image_index']
for name,start in [('euclidean',25),('channel',30),('head',35)]:
    zz=np.concatenate(
        [np.load('/work/pass_%d.npz'%i)['candidate_%s__outputs'%name]
         for i in range(start,start+5)]
        +[np.load('/work/pass_40.npz')['candidate_%s__outputs'%name]])
    p1=zz.argmax(1)
    t=(ix<4)&(p0==3); c=(ix>=4)&(ix<12); u=ix>=12
    print(name,"augmented eligible target",int(np.sum(p1[t]==1)),int(t.sum()),
          "close retention",int(np.sum(p1[c]==p0[c])),int(c.sum()),
          "unrelated retention",int(np.sum(p1[u]==p0[u])),int(u.sum()))
    np.save('/work/aug_outputs_%s.npy'%name,zz)
x=np.load('/work/examples.npy')
crop=zoom(x[:,:,4:60,4:60],(1,1,64/56,64/56),order=1,prefilter=False)
assert crop.shape==x.shape
for k in range(9):
    np.save('/work/crop_%d.npy'%k,crop[4*k:4*k+4])
print("Prepared 9 batches of 4 crop-resized photographs.")
