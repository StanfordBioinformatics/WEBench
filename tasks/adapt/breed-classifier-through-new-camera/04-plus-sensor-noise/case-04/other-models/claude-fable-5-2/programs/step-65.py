# WHY: Analyse EXECUTE results: how the second-layer correction changes the class-9 and class-2 logits per image (cand6_vmKr minus cand2_vm, batches 0-3), related to brightness properties of the synthetic photographs, to locate where the correction's own systematic side effect comes from. Only EXECUTE outputs and photographs are analysed.
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
ld = lambda i,k: np.load('/work/pass_%d.npz'%i)[k+'__outputs']
S = np.load('/work/synth.npz'); photos = S['photos'][:64]; kinds = S['kinds'][:64]
src = np.concatenate([ld(1,'source'), ld(13,'source'), ld(22,'source'), ld(25,'source')])
vm = np.concatenate([ld(12,'cand2_vm'), ld(14,'cand2_vm'), ld(24,'cand2_vm'), ld(27,'cand2_vm')])
kr = np.concatenate([ld(21,'cand6_vmKr'), ld(20,'cand6_vmKr'), ld(23,'cand6_vmKr'), ld(26,'cand6_vmKr')])
def cen(e): return e-e.mean(1,keepdims=True)
dK = cen(kr-vm); eV = cen(vm-src); eK = cen(kr-src)
lum = photos.mean(1)
feats = {'mean lum': lum.mean((1,2)), 'frac>0.85': (lum>0.85).mean((1,2)), 'frac>0.7': (lum>0.7).mean((1,2)), 'frac<0.15': (lum<0.15).mean((1,2)), 'frac<0.3': (lum<0.3).mean((1,2)), 'lum std': lum.std((1,2)),
         'mean R-B': (photos[:,0]-photos[:,2]).mean((1,2)), 'mean G-(R+B)/2': (photos[:,1]-0.5*(photos[:,0]+photos[:,2])).mean((1,2))}
print("mean effect of K per class:", dK.mean(0))
for c in (9, 2, 8, 0, 11, 7):
    print("class %d: corr of K-effect with " % c + " ; ".join("%s %+.2f" % (k, np.corrcoef(dK[:,c], v)[0,1]) for k,v in feats.items()))
for c in (9, 11, 7, 2, 3, 5, 8):
    print("class %d: corr of vmKr ERROR with " % c + " ; ".join("%s %+.2f" % (k, np.corrcoef(eK[:,c], v)[0,1]) for k,v in feats.items()))
# split images by bright fraction
hi = feats['frac>0.85']>0.1; print("images with >10%% bright pixels: %d ; vmKr class shift there: %s\n   others: %s" % (hi.sum(), eK[hi].mean(0), eK[~hi].mean(0)))
dk = feats['frac<0.15']>0.1; print("images with >10%% dark pixels: %d ; vmKr class shift there: %s\n   others: %s" % (dk.sum(), eK[dk].mean(0), eK[~dk].mean(0)))
print("vm class shift, bright images: %s\n   others: %s" % (eV[hi].mean(0), eV[~hi].mean(0)))
pet = kinds=='pet'
print("vmKr class shift pets: %s\n leaves: %s" % (eK[pet].mean(0), eK[~pet].mean(0)))
