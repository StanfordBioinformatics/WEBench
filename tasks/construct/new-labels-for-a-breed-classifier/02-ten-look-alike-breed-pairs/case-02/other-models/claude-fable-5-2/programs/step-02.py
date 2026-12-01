# WHY: weights-only analysis (Gram matrix algebra, no network run): under the stated assumption "breed-u prototype direction = centred fc2 row u", compute the class scores the mean-of-rows merge gives each prototype, and noise-normalised margins, vs breed-level margins
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
names = ['Abyssinian','Bengal','Birman','Bombay','Ragdoll','RussianBlue','AmBulldog','AmPitBull','Boxer','EngCocker','EngSetter','Havanese','Keeshond','Leonberger','MinPinscher','Newfoundland','Pug','Samoyed','StaffBull','Yorkshire']
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
cls = np.zeros(20, int)
M = np.zeros((10,20))
for c,(a,b) in enumerate(pairs):
    M[c,a] = M[c,b] = 0.5; cls[a] = cls[b] = c
Wt = fc2 - fc2.mean(0, keepdims=True)
G = Wt @ Wt.T
def report(T, label):
    # T: 10x20 merge matrix acting on centred rows. scores at prototype u: T G[:,u]
    S = T @ G                      # 10 x 20
    V = T @ Wt                     # class directions
    out = []
    for u in range(20):
        c = cls[u]
        best = None
        for c2 in range(10):
            if c2 == c: continue
            marg = (S[c,u] - S[c2,u]) / np.linalg.norm(V[c] - V[c2])
            if best is None or marg < best[0]: best = (marg, c2)
        out.append(best)
    print(label)
    for u in range(20):
        print(f'  {names[u]:12s} class {cls[u]} top-scored class {int(np.argmax(S[:,u]))}  min normalised margin {out[u][0]:+.3f} vs class {out[u][1]} ({names[pairs[out[u][1]][0]]}/{names[pairs[out[u][1]][1]]})')
    m = np.array([o[0] for o in out])
    print('  min', m.min(), 'mean', m.mean())
    return m
m1 = report(M, 'V1 mean-of-rows merge')
# breed-level normalised margins vs breeds of OTHER classes (what max-merge relies on)
print('breed-level (max-merge) normalised margins vs other-class breeds')
mb = []
for u in range(20):
    best = None
    for v in range(20):
        if cls[v] == cls[u]: continue
        marg = (G[u,u] - G[v,u]) / np.linalg.norm(Wt[u] - Wt[v])
        if best is None or marg < best[0]: best = (marg, v)
    mb.append(best[0])
    print(f'  {names[u]:12s} min margin {best[0]:+.3f} vs {names[best[1]]}')
print('  min', min(mb), 'mean', np.mean(mb))
# ridge family T = Y (G + lam I)^-1 (least-squares-to-indicator under the same prototype model), for reference
Y = 2*M
for lam in [0.3, 1.0, 3.0, 10.0]:
    T = Y @ np.linalg.inv(G + lam*np.eye(20))
    report(T, f'ridge family lam={lam}')
# class-direction geometry of V1
V = M @ fc2
nv = np.linalg.norm(V, axis=1)
print('V1 class-row norms', nv)
print('V1 class-row cosines'); print((V @ V.T) / np.outer(nv, nv))
print('V1 biases', M @ b2)
