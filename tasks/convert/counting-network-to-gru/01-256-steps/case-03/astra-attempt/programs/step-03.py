# WHY: Normalize the power-of-two rescalings and record the recovered circuit algebra.
import numpy as np, json
S=np.load("/work/source_weights.npz")
digital=np.flatnonzero(np.any(S["U"][:,:2]!=0,axis=1)).tolist()
scales={i:float(2*abs(S["U"][i,0])) for i in digital}
scales[29]=4.0
A=[2,6,22,32]
B=[1,5,27,45,49]
C=[17,28,31,36,38]
D=[21,25,34,42,43]
E=[26]
for i in digital:
    rec={int(j):float(S["W"][i,j]*scales[int(j)]/scales[i])
         for j in np.flatnonzero(S["W"][i])}
    print(i, "input",S["U"][i]/scales[i], "bias",S["b"][i]/scales[i],
          "rec",rec,"output",S["V"][:,i]*scales[i])
print("counter 1 increment columns:", C+D)
print("counter 1: q'=q+event-82*p; p'=ReLU(q+event-82*p-81)")
print("counter 2: Q'=Q+p-152*P; P'=ReLU(Q+p-152*P-151)")
print("analogue output columns: initial hold=(-1.5,0,0,1), counter hold=(2,0,0,0),")
print("delay 4=(0,0,2,0), gated delay 5=(0,.5,-1,0), counter pulse=(0,0,0,-1)")
with open("/work/circuit.json","w") as f:
    json.dump({"digital":digital,"scales":scales,"groups":[A,B,C,D,E]},f)
