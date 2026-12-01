# WHY: Compare only EXECUTE-returned outputs and prepare a fixed augmentation comparison set.
import numpy as np
src=np.load('/work/measured.npz')['Z']
for name,start in [('euclidean',16),('channel',19),('head',22)]:
    zz=np.concatenate([np.load('/work/pass_%d.npz'%i)['candidate_%s__outputs'%name]
                       for i in range(start,start+3)])
    p0=src.argmax(1); p1=zz.argmax(1)
    target=np.arange(36)<4
    eligible=target&(p0==3)
    print(name,"target",np.sum(p1[eligible]==1),"/",eligible.sum(),
          "close retained",np.sum(p1[4:12]==p0[4:12]),"/8",
          "unrelated retained",np.sum(p1[12:]==p0[12:]),"/24")
    np.save('/work/original_outputs_%s.npy'%name,zz)
# All flipped photographs, plus the target and close photographs at each of the four fixed shifts.
idx=np.r_[np.arange(36),np.concatenate([36*k+np.arange(12) for k in range(1,5)])]
aug=np.load('/work/augmented.npy')
xx=aug[idx]
for k in range(6):
    np.save('/work/comparison_%d.npy'%k,xx[16*k:min(16*k+16,len(xx))])
measure=np.load('/work/all_measured.npz')
np.savez('/work/comparison_source.npz',
         Z=measure['Z'][1:].reshape(180,4)[idx],
         image_index=idx%36,augmentation_index=idx//36)
print("Comparison batches:",[len(xx[16*k:16*k+16]) for k in range(6)])
