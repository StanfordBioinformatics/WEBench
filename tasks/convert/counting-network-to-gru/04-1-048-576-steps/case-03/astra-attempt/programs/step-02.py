# WHY: Undo power-of-two rescalings and expose symbolic equations and output coefficients.
import numpy as np, json
d=np.load("/work/source_weights.npz")
s=np.zeros(50)
names={}
groups={
    "A":[17,28,31,36,38],
    "B":[1,5,27,45,49],
    "C":[2,6,22,32],
    "D":[21,25,34,42,43],
    "E":[26]
}
fsm=sorted(sum(groups.values(), []))
for i in fsm:
    s[i]=2*abs(d["U"][i,0])
    names[i]="f"+str(i)
other={
    29:("started",4),39:("first_pulse",1),
    40:("pos0",.25),30:("neg0",.25),
    33:("pos1",16),11:("neg1",.0625),
    48:("pos2",8),0:("neg2",.25),
    18:("pos3",.125),12:("neg3",4),
    37:("pos4",.5),4:("neg4",16),
    44:("gated_pos5",.0625),14:("gated_neg5",.0625),
    16:("first_pos_load",16),7:("first_neg_load",16),
    13:("first_pos_hold",.0625),15:("first_neg_hold",1),
    23:("count1",16),41:("pulse1",4),
    46:("count2",4),8:("pulse2",2),
    9:("counter1_pos_load",.0625),47:("counter1_neg_load",.125),
    3:("counter1_pos_hold",8),20:("counter1_neg_hold",4),
    35:("counter2_pos_load",1),19:("counter2_neg_load",2),
    24:("counter2_pos_hold",2),10:("counter2_neg_hold",1),
}
for i,(name,scale) in other.items(): s[i]=scale; names[i]=name
assert np.all(s>0)
A=d["W"]*s[None,:]/s[:,None]
B=d["U"]/s[:,None]
bias=d["b"]/s
out=d["V"]*s[None,:]
for i in range(50):
    print(names[i], "=", bias[i], "+ U", B[i].tolist(),
          "+", [(names[j],float(A[i,j])) for j in np.flatnonzero(A[i])])
for j in range(4):
    print("OUTPUT",j,"constant", d["c"][j],
          "terms",[(names[i],float(out[j,i])) for i in np.flatnonzero(out[j])])
np.savez("/work/normalized.npz", W=A,U=B,b=bias,V=out,c=d["c"],scales=s)
with open("/work/structure.json","w") as f:
    json.dump({"names":names,"groups":groups,"fsm":fsm},f)
