# WHY: Remove globally redundant ReLUs and bound every remaining preactivation over the full input box.
import pickle, sympy as sp, numpy as np
from scipy.optimize import linprog
with open("/work/symbolic.pkl","rb") as f: data=pickle.load(f)
nodes=data["nodes"]
subs={}
reduced={}
def expand(form):
    out={}
    for j,c in form.items():
        term=subs.get(j,{j:sp.S.One})
        for q,a in term.items(): out[q]=out.get(q,0)+c*a
    return {j:sp.factor(c) for j,c in out.items() if c!=0}
for n,node in enumerate(nodes):
    form=expand(node["form"])
    if all(j==0 or j>=13 for j in form) and all(c>=0 for c in form.values()):
        subs[13+n]=form
    elif all(j==0 or j>=13 for j in form) and all(c<=0 for c in form.values()):
        subs[13+n]={}
    else:
        reduced[n]=form
obj=expand(data["objective"])
needed=set()
def visit(j):
    if j<13 or j-13 in needed: return
    n=j-13
    needed.add(n)
    for q in reduced[n]: visit(q)
for j in obj: visit(j)
order=sorted(needed)
idx={13+n:12+i for i,n in enumerate(order)}
N=12+len(order)
def dense(form):
    a=np.zeros(N)
    for j,c in form.items():
        if j: a[j-1 if j<13 else idx[j]]=float(c)
    return a,float(form.get(0,0))
A=[]; B=[]; bounds=[(-1.,1.)]*12+[(0.,None)]*len(order)
LU={}
for n in order:
    a,b=dense(reduced[n])
    kwargs=dict(A_ub=np.array(A) if A else None,b_ub=np.array(B) if B else None,
                bounds=bounds,method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    lo=linprog(a,**kwargs); hi=linprog(-a,**kwargs)
    assert lo.success and hi.success
    L=lo.fun+b; U=-hi.fun+b
    L-=1e-9*(1+abs(L)); U+=1e-9*(1+abs(U))
    LU[n]=(L,U)
    p=idx[13+n]
    ey=np.zeros(N); ey[p]=1
    if U<=0:
        bounds[p]=(0.,0.)
    elif L>=0:
        bounds[p]=(L,U)
        A.extend([a-ey,ey-a]); B.extend([-b,b])
    else:
        bounds[p]=(0.,U)
        A.append(a-ey); B.append(-b)
        slope=U/(U-L)
        A.append(ey-slope*a); B.append(slope*(b-L))
    print(f"R{n}: preactivation [{L:.12g}, {U:.12g}]")
print("Reduced output:",obj)
print("Number of remaining ReLUs:",len(order))
with open("/work/reduced.pkl","wb") as f:
    pickle.dump(dict(forms=reduced,objective=obj,order=order,idx=idx,N=N,LU=LU,
                     lp_A=np.array(A),lp_B=np.array(B),bounds=bounds),f)
