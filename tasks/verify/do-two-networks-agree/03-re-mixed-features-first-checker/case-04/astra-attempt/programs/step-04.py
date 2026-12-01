# WHY: Analyze coefficient signs, proportional row differences, and ReLU hyperplane geometry.
# This uses weights and whole-domain symbolic expressions only.
import numpy as np
S=np.load("/work/symbolic.npz"); C=np.load("/work/answer.npz")
for l in (2,3):
    for n in ("A","B"):
        p=S[f"{n}_pre{l}"]
        ids=np.flatnonzero(C[n.lower()+"_kind"][l-1]==2)
        print(n,l,"unstable coefficient sign counts",
              "all nonpositive",sum(np.max(p[i,1:])<=0 for i in ids),
              "all nonnegative",sum(np.min(p[i,1:])>=0 for i in ids),
              "positive bias",sum(p[i,0]>0 for i in ids))
        print("representative rows (i, const, mincoef, maxcoef, support):",
              [(int(i),p[i,0],p[i,1:].min(),p[i,1:].max(),np.count_nonzero(p[i])) for i in ids[:8]])
pa,pb=S["A_pre2"],S["B_pre2"]
qa=pa/np.max(np.abs(pa),axis=1,keepdims=True)
qb=pb/np.max(np.abs(pb),axis=1,keepdims=True)
for i in [1,3,4,8,10,11,12,14,19,20]:
    j=int(np.argmin(np.max(np.abs(qb-qa[i]),axis=1)))
    ratio=pa[i,0]/pb[j,0]
    d=pa[i]-ratio*pb[j]
    inds=np.flatnonzero(np.abs(d)>1e-10)
    print("row pair",i,j,"ratio",ratio,"exact differing terms",
          [(int(k),float(d[k])) for k in inds])
D=S["defs1"]
print("First-layer first five definitions:\n",D[:5,:17])
# Compare normals, allowing either sign; biases are kept separate.
V=D[:,1:17]
Vn=V/np.max(np.abs(V),axis=1,keepdims=True)
opposite=[]
for i in range(len(V)):
    ds=np.max(np.abs(Vn+Vn[i]),axis=1)
    js=np.flatnonzero(ds<1e-12)
    if len(js):
        j=int(js[0])
        if i<j:
            r=np.max(np.abs(V[i]))/np.max(np.abs(V[j]))
            opposite.append((i,j,D[i,0]+r*D[j,0]))
print("Opposite-normal pairs:",len(opposite),opposite[:35])
for n in ("A","B"):
    y=S[n+"_output_expr"]
    print(n,"symbolic output bias",y[0],"coeff support",np.count_nonzero(y),
          "positive/negative",np.sum(y[1:]>0),np.sum(y[1:]<0))
