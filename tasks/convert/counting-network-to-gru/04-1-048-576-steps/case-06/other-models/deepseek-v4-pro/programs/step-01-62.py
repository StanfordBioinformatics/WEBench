# WHY: Inspect W attributes
import numpy as np
print([a for a in dir(W) if not a.startswith('_')])
