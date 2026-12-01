# WHY: Compare balanced clusterings using weight-derived similarities and the supplied anchor grouping.
import numpy as np,itertools
w=np.load("/work/weights.npz")
features={"fc2":w["fc2_w"],"fc1_product":(w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"]}
for fname in ["directions.npz","path_directions.npz"]:
    z=np.load("/work/"+fname)
    for key in z.files:
        if z[key].shape==(12,32):features[fname+":"+key]=z[key]
z=np.load("/work/spatial_templates.npz")
for key in ["positive_layer6","positive_layer5","positive_layer4","positive_layer3","positive_layer2"]:
    features[key]=z[key].reshape(12,-1)
parts=[]
for third in [u for u in range(12) if u not in [0,7,8]]:
    g1=(0,7,third)
    rest=[u for u in range(12) if u not in g1 and u!=8]
    for ab in itertools.combinations(rest,2):
        g2=(8,)+ab
        left=[u for u in rest if u not in ab]
        for cd in itertools.combinations(left,3):
            if left[0] not in cd:continue
            g4=tuple(u for u in left if u not in cd)
            parts.append((g1,g2,cd,g4))
def corr(f):
    f=f-f.mean(0)
    f/=np.linalg.norm(f,axis=1,keepdims=True)+1e-12
    return f@f.T
sims={}
for name,f in features.items():
    c=corr(f)
    sims[name]=c
    scores=np.array([sum(c[a,b] for g in part for a,b in itertools.combinations(g,2)) for part in parts])
    best=np.argsort(scores)[-3:][::-1]
    print(name,[(round(scores[q],3),parts[q]) for q in best])
np.savez("/work/cluster_geometry.npz",**sims)
