# WHY: Construct an analytic cone-veto variant from head-weight norms and an exact logit-direction solve.
import numpy as np, itertools, json
Z=np.load("/work/source_weights.npz")
A=np.column_stack((Z["fc1_w"],Z["fc1_b"]))
C=Z["fc2_w"]; d=C[1]-C[0]
delta=float(Z["fc2_b"][1]-Z["fc2_b"][0])
i=106
S=float(np.sum(d[d>0]*np.linalg.norm(A[d>0],axis=1)))
K=2*S/np.linalg.norm(A[i])
bias_comp=max(delta,0.0)
J=np.array([45,36,71,42])
e=np.zeros(129); e[-1]=1
options=[]
for pair in itertools.combinations(J.tolist(),2):
    const=tuple(j for j in J if j not in pair)
    try:
        s=np.linalg.solve(C[:,pair],np.array([K/2,-K/2]))
        t=np.linalg.solve(C[:,const],np.array([bias_comp,-bias_comp]))
    except np.linalg.LinAlgError:
        continue
    if np.min(s)<0 or np.min(t)<0:
        continue
    new={pair[k]:s[k]*A[i] for k in range(2)}
    new.update({const[k]:t[k]*e for k in range(2)})
    cost=sum(float(np.sum((new[j]-A[j])**2)) for j in J)
    options.append((cost,pair,const,s,t,new))
assert options, "No nonnegative balanced-logit realization."
cost,pair,const,s,t,new=min(options,key=lambda x:x[0])
U=np.zeros((128,4)); V=np.zeros((129,4))
for k,j in enumerate(J):
    change=new[j]-A[j]
    scale=np.sqrt(np.linalg.norm(change))
    U[j,k]=scale
    V[:,k]=change/scale
np.savez("/work/cone_veto.npz",U=U.astype(np.float64),V=V.astype(np.float64))
meta={"unit":i,"S":S,"K":float(K),"bias_comp":bias_comp,
      "clone_rows":list(pair),"constant_rows":list(const),
      "clone_scales":s.tolist(),"constant_scales":t.tolist(),
      "selection":"minimum weight-update norm among exact nonnegative logit-direction realizations",
      "parameters_from_practice":False}
with open("/work/cone_design.json","w") as f: json.dump(meta,f,indent=2)
print(meta)
print("clone logit coefficients",C[:,pair]@s)
print("constant logit coefficients",C[:,const]@t)
print("rank",np.linalg.matrix_rank(U@V.T),"update norm",np.sqrt(cost))
print("Cone certificate: edited dog-cat margin <= delta - 2*max(delta,0) - S*r < 0")
print("where r=a_106/||A_106|| >= 0 and r >= max(0,a_i/||A_i||) for every d_i>0.")
