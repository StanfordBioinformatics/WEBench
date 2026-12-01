# WHY: Collect source logits for 48 random inputs in batches of 16.
import numpy as np
# We already have rand48.npy saved. Let's run the source network on the first 16.
# We'll do passes sequentially. First, run set0.
