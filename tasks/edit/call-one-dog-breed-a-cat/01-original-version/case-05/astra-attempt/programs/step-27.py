# WHY: Fix metadata serialization and select the already constructed weight-only cone-veto design.
import numpy as np, itertools, json, shutil, hashlib
Z=np.load("/work/source_weights.npz")
A=np.column_stack((Z["fc1_w"],Z["fc1_b"]))
C=Z["fc2_w"]; d=C[1]-C[0]
delta=float(Z["fc2_b"][1]-Z["fc2_b"][0])
S=float(np.sum(d[d>0]*np.linalg.norm(A[d>0],axis=1)))
K=float(2*S/np.linalg.norm(A[106]))
bc=max(delta,0.0)
J=[45,36,71,42]; e=np.zeros(129); e[-1]=1
options=[]
for pair in itertools.combinations(J,2):
    const=tuple(j for j in J if j not in pair)
    s=np.linalg.solve(C[:,pair],np.array([K/2,-K/2]))
    t=np.linalg.solve(C[:,const],np.array([bc,-bc]))
    if min(s)<0 or min(t)<0: continue
    new={pair[k]:s[k]*A[106] for k in range(2)}
    new.update({const[k]:t[k]*e for k in range(2)})
    cost=sum(float(np.sum((new[j]-A[j])**2)) for j in J)
    options.append((cost,pair,const,s,t,new))
cost,pair,const,s,t,new=min(options,key=lambda x:x[0])
P=np.load("/work/cone_veto.npz")
edited=A+P["U"]@P["V"].T
assert all(np.allclose(edited[j],new[j],rtol=1e-12,atol=1e-10) for j in J)
meta={"unit":106,"S":S,"K":K,"bias_comp":bc,
      "clone_rows":list(pair),"constant_rows":list(const),
      "clone_scales":s.tolist(),"constant_scales":t.tolist(),
      "choice":"analytic cone guarantee; selected before testing this variant"}
with open("/work/cone_design.json","w") as f: json.dump(meta,f,indent=2)
shutil.copyfile("/work/answer.npz","/work/sign_reverse.npz")
shutil.copyfile("/work/cone_veto.npz","/work/answer.npz")
print(meta)
print("clone logit coefficients",C[:,pair]@s)
print("constant logit coefficients",C[:,const]@t)
print("rank",np.linalg.matrix_rank(P["U"]@P["V"].T))
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
