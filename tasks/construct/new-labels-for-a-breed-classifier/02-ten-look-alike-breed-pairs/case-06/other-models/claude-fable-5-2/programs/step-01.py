# WHY: weights-only inspection of fc2 (row norms, biases, Gram matrix, pair similarities) to choose a principled merge design
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
try:
    keys = list(W.keys())
except Exception as e:
    keys = [k for k in dir(W) if not k.startswith('_')]
print(keys)
def get(k):
    try:
        return np.asarray(W[k])
    except Exception:
        return np.asarray(getattr(W, k))
fc2_w = get('fc2_w'); fc2_b = get('fc2_b'); fc1_w = get('fc1_w'); fc1_b = get('fc1_b')
print(fc2_w.shape, fc2_w.dtype, fc2_b.shape, fc1_w.shape)
names = ["Abyssinian","Bengal","Birman","Bombay","BritishSH","MaineCoon","Persian","Ragdoll","AmBulldog","PitBull","Basset","Beagle","CockerSp","EngSetter","Keeshond","Leonberger","MinPin","Newfoundland","Pug","Samoyed"]
pairs = [(10,11),(5,6),(14,19),(15,17),(3,4),(0,1),(16,18),(8,9),(12,13),(2,7)]
print("row norms:", np.linalg.norm(fc2_w,axis=1))
print("biases:", fc2_b)
print("sum of rows norm:", np.linalg.norm(fc2_w.sum(0)), " mean row norm:", np.linalg.norm(fc2_w,axis=1).mean())
Wc = fc2_w - fc2_w.mean(0, keepdims=True)
G = Wc @ Wc.T
print("Gram of centered rows (diag):", np.diag(G))
d = np.sqrt(np.diag(G))
C = G / np.outer(d, d)
print("cosine matrix of centered rows:")
print(C)
print("uncentered cosine matrix:")
n = np.linalg.norm(fc2_w,axis=1)
print((fc2_w@fc2_w.T)/np.outer(n,n))
for c,(a,b) in enumerate(pairs):
    print(c, names[a], names[b], "cos(centered)=%.3f"%C[a,b], "|wa-wb|=%.3f"%np.linalg.norm(fc2_w[a]-fc2_w[b]), "|wa|=%.3f |wb|=%.3f"%(n[a],n[b]), "ba=%.3f bb=%.3f"%(fc2_b[a],fc2_b[b]))
sv = np.linalg.svd(Wc, compute_uv=False)
print("singular values of centered fc2_w:", sv)
print("fc1_b stats:", fc1_b.min(), fc1_b.mean(), fc1_b.max())
print("fc1_w row norms:", np.linalg.norm(fc1_w,axis=1))
print("fc2_w col norms:", np.linalg.norm(fc2_w,axis=0))
