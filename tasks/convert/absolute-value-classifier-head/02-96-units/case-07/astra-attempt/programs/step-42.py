# WHY: Summarize saved EXECUTE measurements and verify candidate integrity, without evaluating networks.
import numpy as np
from pathlib import Path
exec(Path('/work/summarize.py').read_text())
a=np.load('/work/answer.npz')
b=np.load('/work/corrected_candidate.npz')
print('Weights unchanged since correction:',all(np.array_equal(a[k],b[k]) for k in a.files))
