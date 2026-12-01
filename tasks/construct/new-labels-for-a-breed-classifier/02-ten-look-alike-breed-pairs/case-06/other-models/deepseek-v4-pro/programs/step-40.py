# WHY: List saved candidates to see which ones exist.
import os
files = [f for f in os.listdir('/work') if f.startswith('candidate_')]
print(files)
