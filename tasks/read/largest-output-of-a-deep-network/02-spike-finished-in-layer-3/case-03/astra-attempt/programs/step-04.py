# WHY: Simplify symbolic ReLUs using globally valid interval bounds over [-1,1]^12.
import numpy as np, pickle
with open("/work/symbolic.pkl","rb") as f:
    d=pickle.load(f)
needed=d["needed"]
subs={}
bounds={j:(-1.,1.) for j in range(12)}
bounds[12]=(1.,1.)
nodes={}
prebounds={}
def expand(row):
    out={}
    for j,a in row.items():
        for t,v in subs.get(j,{j:1.}).items():
            out[t]=out.get(t,0.)+a*v
    return {j:v for j,v in out.items() if v != 0}
def interval(row):
    lo=hi=0.
    for j,a in row.items():
        l,u=bounds[j]
        lo+=a*(l if a>0 else u)
        hi+=a*(u if a>0 else l)
    return lo,hi
def fmt(row):
    return " ".join(f"{v:+.12g}*{('x'+str(j)) if j<12 else ('1' if j==12 else 'q'+str(j))}"
                    for j,v in sorted(row.items()))
for q in sorted(needed):
    row=expand(d["atoms"][q-13])
    l,u=interval(row)
    if u<=0:
        subs[q]={}
        print("REMOVE",q,"identically zero",l,u)
    elif l>=0:
        subs[q]=row
        print("REMOVE",q,"globally linear",l,u)
    else:
        nodes[q]=row
        bounds[q]=(0.,u)
        prebounds[q]=(l,u)
        subs[q]={q:1.}
        print("KEEP",q,"preactivation interval",l,u)
out=expand({j:v for j,v in enumerate(d["out"]) if v})
print("\nREDUCED OUTPUT:",fmt(out))
print("REMAINING NODES:",len(nodes))
for q,row in nodes.items():
    print("q"+str(q),"= relu(",fmt(row),")")
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes,bounds=bounds,prebounds=prebounds,out=out),f)
