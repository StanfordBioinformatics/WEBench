# WHY: Split rand48.npy into 6 sets of 8 inputs for efficient probing, but first let's just run source on the 3 sets of 16 to get logits for pseudo-labeling.
import numpy as np

# We already have rand48.npy and its 3 subsets (16 each). Let's run source on set0, set1, set2.
# We'll do that in EXECUTE passes. But we need to write a block for each pass.
# To save replies, we can combine multiple EXECUTE calls? No, each reply one action.
# Let's run source on set0 now.
