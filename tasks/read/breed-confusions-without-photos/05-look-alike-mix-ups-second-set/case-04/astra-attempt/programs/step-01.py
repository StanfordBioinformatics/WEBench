# WHY: Inspect the supplied weights and enumerate candidate maps from the public cycle law, without running the network.
import numpy as np, itertools, os
os.makedirs("/work", exist_ok=True)
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "mean/std", float(a.mean()), float(a.std()))
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
def quad_maps(q):
    out={tuple(q)}
    for perm in itertools.permutations(q):
        s=dict(zip(q,perm))
        if any(s[i]==i for i in q): continue
        cycles=[]; seen=set()
        for i in q:
            if i in seen: continue
            c=[]; x=i
            while x not in seen:
                seen.add(x); c.append(x); x=s[x]
            cycles.append(c)
        if sorted(map(len,cycles)) not in ([2,2],[4]): continue
        for high in itertools.product([False,True],repeat=len(cycles)):
            f={i:i for i in q}
            for c,h in zip(cycles,high):
                if h:
                    for i in c: f[i]=s[i]
            out.add(tuple(f[i] for i in q))
    return sorted(out)
cats=[0,3,5,6]; dogs=[1,2,4,7]
cm,dm=quad_maps(cats),quad_maps(dogs)
maps=[]
for c in cm:
    for d in dm:
        f=np.arange(8)
        f[cats]=c; f[dogs]=d; maps.append(f)
maps=np.array(maps)
np.save("/work/candidate_maps.npy",maps)
np.save("/work/candidate_scores.npy", np.eye(8,dtype=np.float64)[maps])
print("quad maps",len(cm),len(dm),"total",len(maps))
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
