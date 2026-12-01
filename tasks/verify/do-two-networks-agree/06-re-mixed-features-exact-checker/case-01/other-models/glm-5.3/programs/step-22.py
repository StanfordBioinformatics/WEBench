# WHY: Reduce each probe batch to 8 points so each pass uses 16 samples.
import numpy as np
for r in ['015','030','050']:
    b = np.load(f'/work/b_r{r}.npy')
    np.save(f'/work/b_r{r}a.npy', b[:8])
    np.save(f'/work/b_r{r}b.npy', b[8:])
    print(r, b[:8].shape, b[8:].shape)
