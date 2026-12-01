import numpy as np, os
# find results file
cands=[f for f in os.listdir('/work') if f.startswith('execute') or f.startswith('result')]
print(cands)
# load state
# (adjust based on actual file)
