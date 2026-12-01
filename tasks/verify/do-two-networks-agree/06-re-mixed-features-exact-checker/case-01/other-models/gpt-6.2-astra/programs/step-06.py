# WHY: Bound unmatched layer-2 pre-activations globally by LP and collect maximizing witnesses on the full input box.
import numpy as np,pickle,collections
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f:E,U,delta,D,ans=pickle.load(f)
def gr(n,l):
    return set(ans[f"{n}_group"][l][ans[f"{n}_kind"][l]==2].astype(int))
a,b=gr("a",1),gr("b",1)
e1=np.array(E[0],float); e2=np.array(E[1],int)
ineq=np.column_stack((e1[:,1:],-np.eye(len(e1))))
rhs=-e1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*len(e1)
opt={};witness={}
for k,r in enumerate(e2):
    if np.any(r[17:]>0):
        continue
    res=linprog(np.r_[-r[1:17],-r[17:]],A_ub=ineq,b_ub=rhs,bounds=bounds,method="highs")
    assert res.success,res.message
    opt[k]=r[0]-res.fun
    witness[k]=res.x[:16]
for label,sel in (("common",a&b),("A only",a-b),("B only",b-a)):
    arr=sorted([(opt[k],int(k)) for k in sel if k in opt],reverse=True)
    if arr:
        print(label,len(arr),"positive",sum(z>1e-8 for z,k in arr),"top",arr[:15],"bottom",arr[-4:])
pairs={}
for ai in a-b:
    bi=min(b-a,key=lambda k:np.count_nonzero(e2[k]!=e2[ai]))
    pairs[ai]=bi
print("maxima of example pairs")
for ai,bi in sorted(pairs.items())[:20]:
    print(ai,bi,opt[ai],opt[bi],sorted((e2[ai]-e2[bi])[e2[ai]!=e2[bi]].tolist()))
with open("/work/global_lp.pkl","wb") as f:pickle.dump((opt,witness,pairs),f)
