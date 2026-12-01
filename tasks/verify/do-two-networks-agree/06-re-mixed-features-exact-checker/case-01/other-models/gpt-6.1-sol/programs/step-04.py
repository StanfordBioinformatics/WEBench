# WHY: Analyze symbolic group overlap, bounds, and dependencies; no network is evaluated.
import numpy as np, pickle, collections
D=np.load("/work/weights_copy.npz")
C=np.load("/work/answer.npz")
with open("/work/symbolic.pkl","rb") as f: S=pickle.load(f)
for l,info in enumerate(S["info"]):
    members=collections.defaultdict(list)
    for n,p in [("A","a"),("B","b")]:
        for i in range(256):
            if C[p+"_kind"][l,i]==2:
                members[int(C[p+"_group"][l,i])].append((n,i,C[p+"_scale"][l,i]))
    shared=[g for g,m in members.items() if len(set(v[0] for v in m))==2]
    private=[g for g in members if g not in shared]
    print("LAYER",l+1,"shared",len(shared),"private",len(private),
          "multiplicity",collections.Counter(len(v) for v in members.values()))
    if l==0:
        for g in private:
            e=info["defs"][g]
            lo,hi=info["bounds"][0][0]  # overwritten below with symbolic bounds
            radius=sum(abs(v) for v in e[1:])
            if abs(e[0])>=radius*.7 or len(members[g])>1:
                print(" private",g,"members",members[g],"const",e[0],
                      "radius",radius,"terms",e[1:])
    start=info["start"]
    older_private=set()
    if l:
        prev=S["info"][l-1]
        for g,e in enumerate(info["defs"]):
            depends=sum(v!=0 for v in e[prev["start"]:])
            if g in private and depends<=2:
                print(" sparse previous deps",g,"count",depends)
print("First-layer biases (all distinct pairs as stored):")
for n in "AB":
    w=D[n+"_W1"]; b=D[n+"_b1"]; r=np.sum(np.abs(w),axis=1)
    order=np.argsort((r+b)/(r+1e-100))
    for i in order[:16]:
        print(n,int(i),"b",b[i],"radius",r[i],"upper",b[i]+r[i],"weights",w[i].tolist())
