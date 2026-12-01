# WHY: Verify in code (no transcription) that answer.npz holds exactly the pair sums
# of fc2_w rows, and check the saved EXECUTE outputs: does candidate A's output equal
# the sum of the two corresponding source logits, row by row?
import numpy as np

def get(name):
    try:
        v = W[name] if isinstance(W, dict) else None
        if v is not None: return np.asarray(v, dtype=np.float64)
    except Exception: pass
    try: return np.asarray(getattr(W, name), dtype=np.float64)
    except Exception: pass
    return np.asarray(globals()[name], dtype=np.float64)

fc2_w = get('fc2_w'); fc2_b = get('fc2_b')
pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]

A = np.load('/work/answer.npz')
Aw, Ab = A['new_fc2_w'], A['new_fc2_b']
exp_w = np.stack([fc2_w[a]+fc2_w[b] for a,b in pairs])
exp_b = np.stack([fc2_b[a]+fc2_b[b] for a,b in pairs])
print("answer.npz rows == pair sums:", np.allclose(Aw, exp_w, atol=0),
      "max abs diff:", np.max(np.abs(Aw-exp_w)))
print("answer.npz bias == pair sums:", np.allclose(Ab, exp_b), np.max(np.abs(Ab-exp_b)))
print("row norms of answer.npz:", np.round(np.linalg.norm(Aw,axis=1),3))
print("expected pair-sum norms:", np.round(np.linalg.norm(exp_w,axis=1),3))

B = np.load('/work/candB.npz')
Bw = B['new_fc2_w']
expB = np.stack([np.maximum(fc2_w[a],fc2_w[b]) for a,b in pairs])
print("candB rows == componentwise max:", np.allclose(Bw, expB))

# now compare EXECUTE outputs numerically
out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
src = np.stack([o[0][0] for o in out])   # (5,20)
cA  = np.stack([o[1][0] for o in out])  # (5,10)
cB  = np.stack([o[2][0] for o in out])  # (5,10)
print("\nsource shape", src.shape, "A", cA.shape)
sums = np.stack([src[:,a]+src[:,b] for a,b in pairs], axis=1)
print("A outputs minus source pair sums (per input):")
print(np.round(cA - sums, 4))
mxs = np.stack([np.maximum(src[:,a],src[:,b]) for a,b in pairs], axis=1)
print("B outputs minus source pair maxes (per input):")
print(np.round(cB - mxs, 4))
print("source argmax units:", src.argmax(1))
