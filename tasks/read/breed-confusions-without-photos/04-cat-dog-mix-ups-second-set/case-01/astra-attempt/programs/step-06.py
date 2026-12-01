# WHY: Evaluate fixed cross-species pair orientations using only Gram matrices of weights.
import numpy as np, itertools
np.set_printoptions(precision=3, suppress=True, linewidth=180)
cats={2,4,5,6}
pairs=[(0,6),(1,2),(3,5),(7,4)]  # dog label, cat label
v=W["fc2_w"]-W["fc2_w"].mean(axis=0,keepdims=True)
mats={"fc2":v, "head":v@W["fc1_w"]}
z=mats["head"].copy()
for l in [6,5,4,3,2]:
    k=W[f"conv{l}_w"]
    t=k.sum(axis=(2,3))
    if l==4:
        q=np.zeros((96,96))
        for g in range(4): q[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
        t=q+np.eye(96)
    z=z@t
    mats[f"through{l}"]=z.copy()
for name,z in mats.items():
    G=z@z.T
    G=G/np.outer(np.sqrt(np.diag(G)),np.sqrt(np.diag(G)))
    results=[]
    for bits in itertools.product([0,1],repeat=4):
        f=np.arange(8)
        for bit,(d,c) in zip(bits,pairs):
            if bit: f[d],f[c]=c,d
        s=np.array([1 if j in cats else -1 for j in range(8)])
        inv=np.argsort(f)
        t=s[inv]
        score=float(t@G@t)
        # Qualitative cat morphology: Siamese--Birman--Ragdoll--Persian.
        chain=G[f[6],f[2]]+G[f[2],f[5]]+G[f[5],f[4]]
        distant=G[f[6],f[4]]
        results.append((score, chain-distant, bits, f.tolist()))
    results.sort(reverse=True)
    print(name, "best species partitions (score, cat-chain contrast, swaps, map)")
    for row in results[:6]: print(row)
u,s,vt=np.linalg.svd(mats["head"],full_matrices=False)
print("Head left singular vectors (columns descending singular values):")
print(u)
for n in [1,2]:
    z=mats["head"]-(u[:,:n]*s[:n])@vt[:n]
    G=z@z.T
    print("Head cosine after removing",n,"leading weight directions")
    print(G/np.outer(np.sqrt(np.diag(G)),np.sqrt(np.diag(G))))
