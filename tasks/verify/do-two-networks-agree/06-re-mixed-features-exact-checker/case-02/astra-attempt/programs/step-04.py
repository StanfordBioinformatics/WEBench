# WHY: Compare exact symbolic groups and weight-derived bounds to locate structural differences.
import numpy as np, pickle, collections
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
W=np.load("/work/weights_copy.npz")
for l,hist in enumerate(S["history"],1):
    members=collections.defaultdict(list)
    for n in ["A","B"]:
        for i in range(256):
            if S["cert"][n]["kind"][l-1,i]==2:
                members[int(S["cert"][n]["group"][l-1,i])].append((n,i))
    categories=collections.Counter()
    for k,m in members.items():
        categories["".join(sorted(set(n for n,i in m)))] += 1
    print("LAYER",l,"group categories",categories,
          "sizes",collections.Counter(map(len,members.values())))
    if l==1:
        for k,g in enumerate(hist["groups"]):
            m=members[k]
            if len(set(n for n,i in m))==1:
                print("exclusive group",k,"members",m,"e",g["e"])
        print("first 12 shared:")
        shown=0
        for k,g in enumerate(hist["groups"]):
            if len(set(n for n,i in members[k]))==2 and shown<12:
                print(k,members[k],g["e"])
                shown+=1
for n in ["A","B"]:
    rad=np.abs(W[n+"_W1"]).sum(axis=1)
    ratio=np.divide(W[n+"_b1"],rad,out=np.zeros_like(rad),where=rad>0)
    print(n,"b/radius quantiles",np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]))
