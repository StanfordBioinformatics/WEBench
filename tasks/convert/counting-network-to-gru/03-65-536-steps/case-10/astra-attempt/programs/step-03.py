# WHY: Undo the power-of-two rescalings algebraically and verify the inferred components.
import numpy as np, json
d=np.load("/work/source_weights.npz")
W,U,b,V,c=[d[k] for k in ("W","U","b","V","c")]
fsm=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
groups={"A":[3,12,39,44,51],"B":[9,10,17,35,40],
        "C":[16,29,36],"D":[26,45,49]}
s=np.ones(52)
for i in fsm: s[i]=2*abs(U[i,0])
names={i:f"f{i}" for i in fsm}
pos=[5,2,6,23,25,32,31,8]
neg=[20,34,11,24,19,27,14,28]
for chain,sign in [(pos,"pos"),(neg,"neg")]:
    s[chain[0]]=abs(U[chain[0],2])
    names[chain[0]]=f"{sign}0"
    for j in range(1,8):
        s[chain[j]]=W[chain[j],chain[j-1]]*s[chain[j-1]]
        names[chain[j]]=f"{sign}{j}"
extra={37:("one",16),15:("initial",1),46:("count25",1),
       41:("pulse25",1/16),30:("count243",4),7:("pulse243",1),
       33:("initial_pos_gate",2),47:("initial_neg_gate",8),
       48:("initial_pos_memory",1),21:("initial_neg_memory",1),
       1:("p_pos_gate",1/16),38:("p_neg_gate",1),
       42:("p_pos_memory",16),0:("p_neg_memory",4),
       50:("q_pos_gate",4),13:("q_neg_gate",2),
       43:("q_pos_memory",8),18:("q_neg_memory",1),
       22:("read_pos",2),4:("read_neg",2)}
for i,(name,scale) in extra.items():
    names[i]=name;s[i]=scale
assert len(names)==52
A=W*s[None,:]/s[:,None]; B=U/s[:,None]; bias=b/s; R=V*s[None,:]
for i in range(52):
    terms=[f"{A[i,j]:g}*{names[j]}" for j in np.flatnonzero(A[i])]
    terms += [f"{B[i,j]:g}*x{j}" for j in np.flatnonzero(B[i])]
    if bias[i]:terms.append(f"{bias[i]:g}")
    print(names[i],":"," + ".join(terms))
for j in range(4):
    print("y",j,":",c[j],"+"," + ".join(f"{R[j,i]:g}*{names[i]}" for i in np.flatnonzero(R[j])))
np.savez("/work/normalized_source.npz", W=A,U=B,b=bias,V=R,c=c,scales=s)
with open("/work/structure.json","w") as f:
    json.dump({"fsm":fsm,"groups":groups,"pos":pos,"neg":neg,
               "names":names},f,indent=2)
