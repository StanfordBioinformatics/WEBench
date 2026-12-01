# WHY: Identify concave second-layer affine/ReLU expressions and their structural
# roles, to formulate whole-domain LP bounds rather than pointwise evaluations.
import pickle, numpy as np
S=pickle.load(open("/work/state.pkl","rb"))
L=S["layers"][1]
ga=set(S["groups"]["A"][1,S["kinds"]["A"][1]==2].astype(int))
gb=set(S["groups"]["B"][1,S["kinds"]["B"][1]==2].astype(int))
for title,ks in [("shared",sorted(ga&gb)),("A-only",sorted(ga-gb)),("B-only",sorted(gb-ga))]:
    print("\n",title,len(ks))
    concave=[]; convex=[]
    for k in ks:
        e=L["definitions"][k]
        cs=e[16:-1]
        if all(v<=0 for v in cs):concave.append(k)
        if all(v>=0 for v in cs):convex.append(k)
    print("concave",len(concave),"convex",len(convex))
    for k in ks[:10]:
        e=L["definitions"][k]
        print("group",k,"input coefficient range",min(e[:16]),max(e[:16]),
              "g +/- counts",sum(v>0 for v in e[16:-1]),sum(v<0 for v in e[16:-1]),
              "g range",min(e[16:-1]),max(e[16:-1]),"constant",e[-1],"upper",L["us"][k])
print("\nFirst-layer stable units:")
for n in "AB":
    for kind in (0,1):
        ix=np.flatnonzero(S["kinds"][n][0]==kind)
        print(n,kind,ix.tolist())
print("Layer-2 group memberships and scales, first A-only groups:")
for k in sorted(ga-gb)[:10]:
    for n in "AB":
        ix=np.flatnonzero((S["groups"][n][1]==k)&(S["kinds"][n][1]==2))
        if len(ix):
            print(k,n,[(int(i),S["scales"][n][1,i],
                         tuple(float(v/L["d"]) for v in L["bounds"][n][i])) for i in ix])
