# WHY: Build a final replication set: 16 bull-type base images (already measured at natural contrast in passes 4-9) amplified x8 in standardized space, so that within-pattern increments of every within-group pair gap can be computed on group A's own pattern type. Only creates inputs.
import numpy as np, json
sw = np.concatenate([np.load('/work/sweep_%02d.npy'%i) for i in range(1,9)]); swm = json.load(open('/work/sweep_meta.json'))
keys = ['A|white|plain|green','A|white|chest+blaze|green','A|cream|mask+chest|green','A|fawn|plain|green','A|redbrown|mask+chest|green','A|chocolate|chest+blaze|green','A|bluegrey|plain|green','A|brindle|mask+chest|green','A|black|mask+chest|green','A|white|patches-on-white|beige','A|redbrown|patches-on-white|beige','A|fawn|chest+blaze|beige','A|black|plain|beige','A|brindle|patches-on-white|beige','A|black|white patches smooth|grey','A|white|black patches smooth|snow']
idx = [swm.index(k) for k in keys]
P = np.clip(8.0*sw[idx], -100, 100)
print(P.shape, P.min(), P.max(), idx)
np.save('/work/rep_01.npy', P.astype(np.float64))
json.dump({'keys':keys,'idx':idx}, open('/work/rep_meta.json','w'))
