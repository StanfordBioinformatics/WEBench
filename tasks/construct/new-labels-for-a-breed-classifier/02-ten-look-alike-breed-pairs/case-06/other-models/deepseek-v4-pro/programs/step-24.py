# WHY: Generate more random inputs for evaluation and run source on them to collect h.
import numpy as np

# We already have random_inputs.npy (used in pass 1 and 2), random_inputs2.npy, ... up to 7.
# Let's list them.
import os
files = [f for f in os.listdir('/work') if f.startswith('random_inputs') and f.endswith('.npy')]
print(files)
# We'll run source on those not yet used. Pass 1 and 2 used random_inputs.npy.
# So we should run on the others.
