# WHY: Find exact proportional weight/bias rows and their output coefficients, using weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
groups_all={}
for k in range(1,7):
    A=np.column_stack([D[f"W{k}"],D[f"b{k}"]])
    groups=[]
    for i,row in enumerate(A):
        matched=False
        for g in groups:
            ref=A[g[0][0]]
            j=np.flatnonzero(ref)[0]
            scale=row[j]/ref[j]
            if scale!=0 and np.array_equal(row,scale*ref):
                g.append((i,float(scale)));matched=True;break
        if not matched: groups.append([(i,1.0)])
    groups_all[k]=groups
    print("LAYER",k,"groups",len(groups))
    for g in groups:
        print(g)
    if k==6:
        c=D["W7"][0]
        print("Output group coefficients (+,-):")
        for g in groups:
            cp=sum(c[i]*s for i,s in g if s>0)
            cm=sum(c[i]*(-s) for i,s in g if s<0)
            print(g[0][0],cp,cm,"sum",cp+cm)
    singles=[g[0][0] for g in groups if len(g)==1]
    for i in singles:
        if np.count_nonzero(D[f"W{k}"][i])<=2:
            print("Singleton",i,"weights",[(int(j),D[f"W{k}"][i,j]) for j in np.flatnonzero(D[f"W{k}"][i])],"bias",D[f"b{k}"][i])
import pickle
with open("/work/groups.pkl","wb") as f: pickle.dump(groups_all,f)
