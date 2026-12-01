# WHY: Run source on all 100 original images (batches of 16) to get baseline source predictions.
# We'll do batch 0-15 first.
import numpy as np

orig_batch = np.load('/work/orig_batch_0_15.npy')
print("orig_batch shape:", orig_batch.shape)
# We'll need to execute, but we can only do one action per reply. So we'll issue an execute block.
# Let's just print that we will run.
