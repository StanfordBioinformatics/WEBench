# WHY: Prepare a second batch of 8 probes (7 further source-like cartoons with different backgrounds + 1 unaffected-like cartoon) for the hidden-unit read-outs, so that the source-activity strata used for the target-row un-boost rest on 6-7 probes per group rather than 3.
import numpy as np
P16 = np.load('/work/probes16.npy'); PB = np.load('/work/probesB.npy')
sel = np.vstack([PB[[5, 6, 9, 10, 11, 12, 13]], P16[[0]]])
np.save('/work/probes_support2.npy', sel)
print(sel.shape, "order: Bom_dark, Bom_grass, RBl_wood, Sph_grey, Pyr_patch_snow, Sam_indoor, Whe_indoor, Aby")
