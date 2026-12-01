# WHY: Run the candidate from the last step (orthogonalize_rows, which we saved) on the 16 random images to evaluate logit changes.
import numpy as np
# Load the current answer (which is the orthogonalize_rows candidate)
# Actually, the last saved candidate is from the orthogonalize_rows block? No, the last saved was from "orthogonal Procrustes per group" which is similar. The file /work/answer.npz is that one.
# We'll run it in the next execute block.
print("Will run candidate on random16")
