# WHY: Load the saved EXECUTE results and check exactly whether the candidate
# output layers reproduce sums of the source logits (a pure consistency diagnostic
# of already-built candidates; no weights are fitted).
import numpy as np, json, os

print(os.listdir('/work'))
try:
    meta = json.load(open('/work/execute_1_meta.json'))
    print(json.dumps(meta)[:2000])
except Exception as e:
    print("meta err", e)

out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
print(type(out), getattr(out, 'shape', None), getattr(out, 'dtype', None))
arr = np.asarray(out)
print(repr(arr)[:500])
