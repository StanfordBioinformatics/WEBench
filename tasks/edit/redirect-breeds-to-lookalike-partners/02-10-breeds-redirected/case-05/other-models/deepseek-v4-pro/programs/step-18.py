# WHY: Run source and candidate networks on the 128 random inputs to evaluate prediction consistency.
# We'll run source, candidate_avg, candidate_sum, candidate_keep.
import numpy as np
# We need to run execute blocks. We'll do one network at a time to manage passes? Actually we can run up to 16 samples per pass, and 4 networks * 128 inputs would be 512 samples, which is 32 passes (since 16 samples per pass). That's a lot. We can sample a subset.
# Let's run on the 8 sample inputs first for candidate_sum and candidate_src.
