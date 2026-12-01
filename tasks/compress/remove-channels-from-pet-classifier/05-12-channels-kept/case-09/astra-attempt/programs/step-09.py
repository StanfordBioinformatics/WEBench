# WHY: Analyze the completed sanity pass only; do not alter or select weights from its results.
import numpy as np
from pathlib import Path
import hashlib
P=np.load('/work/pass_1.npz')
print('Saved result keys:',P.files)
for key in P.files:
    a=P[key]
    print(key,a.shape,'finite',bool(np.isfinite(a).all()),'range',float(a.min()),float(a.max()))
source=P['source__outputs']
candidate=P['answer__outputs']
print('Source synthetic predictions:',source.argmax(axis=1))
print('Candidate synthetic predictions:',candidate.argmax(axis=1))
print('Synthetic prediction agreement:',int(np.sum(source.argmax(axis=1)==candidate.argmax(axis=1))),'/ 8')
digest=hashlib.sha256(Path('/work/answer.npz').read_bytes()).hexdigest()
assert digest==Path('/work/frozen_answer.sha256').read_text().strip()
print('Answer hash unchanged:',digest)
