# WHY: Run more diverse batches to further confirm within-group winners.
import numpy as np
import os

# We'll run batches 3-9 via separate execute calls.
# First, let's queue them by saving a list of batch files.
batches_to_run = ['/work/batch_3.npy', '/work/batch_4.npy', '/work/batch_5.npy', 
                  '/work/batch_6.npy', '/work/batch_7.npy', '/work/batch_8.npy', 
                  '/work/batch_9.npy']
print("Batches ready to run:", batches_to_run)
