# WHY: Undo the power-of-two rescaling and display symbolic recurrences, using weights only.
import numpy as np
a=np.load("/work/source_weights.npz")
s=np.array([.125,1,.25,.5,.125,1,1,16,.5,2,1,.0625,16,.0625,4,.5,
            .125,.125,16,4,4,16,.0625,.125,4,4,16,16,4,.0625,4,4,
            .0625,4,.125,4,.0625,.0625,.0625,4,4,1,.5,.0625])
N=a["W"]*s[None,:]/s[:,None]
M=a["U"]/s[:,None]
bb=a["b"]/s
O=a["V"]*s[None,:]
names={
0:"A_C++",16:"A_A++",21:"A_C-+",25:"A_B-+",28:"A_A--",31:"A_B++",
18:"B_A-+",22:"B_C+-",26:"C_B+-",36:"C_B--",37:"C_A+-",40:"C_C--",
29:"started",34:"first_pulse",4:"count64",32:"pulse64",10:"count98",24:"pulse98",
33:"pos0",13:"pos1",17:"pos2",39:"pos3",7:"pos4",9:"pos5",
6:"neg0",42:"neg1",12:"neg2",3:"neg3",27:"neg4",41:"neg5",
19:"first_pos_gate",15:"first_neg_gate",5:"first_pos_acc",38:"first_neg_acc",
1:"count64_neg_gate",2:"count64_pos_gate",20:"count64_neg_acc",43:"count64_pos_acc",
11:"count98_pos_gate",23:"count98_neg_gate",8:"count98_pos_acc",14:"count98_neg_acc",
30:"read_pos",35:"read_neg"}
for i in sorted(names, key=lambda i:names[i]):
    print(names[i],": b=",bb[i]," U=",M[i].tolist(),
          " W=",[(names[j],N[i,j]) for j in np.flatnonzero(N[i])],
          " output=",O[:,i].tolist())
np.savez("/work/normalized_weights.npz",W=N,U=M,b=bb,V=O,c=a["c"],scale=s)
