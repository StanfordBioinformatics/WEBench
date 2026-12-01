# WHY: Inspect symbolic expressions and box bounds to locate the obstruction to equivalence; no pointwise activations are computed.
import numpy as np
s=np.load("/work/algebra_state.npz"); c=np.load("/work/certificate_work.npz")
for l in [1,2,3]:
    print("\nLAYER",l)
    for n in ["A","B"]:
        low=s[f"{n}_lower{l}"];up=s[f"{n}_upper{l}"]
        ki=c[n+"_kind"][l-1]
        print(n,"lower quantiles",np.quantile(low,[0,.1,.5,.9,1]),
              "upper quantiles",np.quantile(up,[0,.1,.5,.9,1]))
        if l==2:
            for i in ([0,8,11,12,13,19,20,21,25,27,30] if n=="A" else [0,6,192,24,63,49,37,181,66,64,14]):
                e=s[f"{n}_pre{l}"][i]
                print(n,i,"kind",ki[i],"bounds",low[i],up[i],
                      "constant",e[0],"x nonzero",np.count_nonzero(e[1:17]),
                      "g nonzero",np.count_nonzero(e[17:529]),
                      "g range", (e[17:529].min(),e[17:529].max()))
print("\nFirst-layer group bounds:")
u=s["hi1"][17:17+len(s["refs1"])]
print("u quantiles",np.quantile(u,[0,.25,.5,.75,1]))
print("groups with u < 0.1:",[(i,float(z)) for i,z in enumerate(u) if z<.1])
print("First-layer unique proportional forms, sign-independent:")
r=s["refs1"][:,:17]
norm=r/np.max(np.abs(r),axis=1,keepdims=True)
d=np.max(np.abs(norm[:,None,:]-norm[None,:,:]),axis=2)
np.fill_diagonal(d,np.inf)
print("Duplicate groups:",np.argwhere(d==0)[:30])
print("First 10 first-layer group forms:\n",r[:10])
