# WHY: Apply an exact positive diagonal change of coordinates to the parameters,
# revealing the clock/counter equations without evaluating a network step.
import numpy as np
labels = [
    ("A",15,1/32), ("a",2,1), ("ar",10,2),
    ("B",13,1), ("b",18,2), ("br",14,16),
    ("C",0,8), ("c",12,1/4), ("cr",11,16),
    ("u",4,1/4), ("D",8,1), ("d",9,1/4),
    ("v",7,1/2), ("E",1,32), ("e",17,1/4),
    ("F",16,4), ("f",6,8),
    ("z",3,1/8), ("w",5,8)
]
idx = np.array([i for _,i,_ in labels])
s = np.array([s for _,_,s in labels])
M = s[:,None] * W["W"][np.ix_(idx,idx)] / s[None,:]
beta = s * W["b"][idx]
initial = s * W["h0"][idx]
readout = W["V"][:,idx] / s[None,:]
for k,(name,_,_) in enumerate(labels):
    terms = [(labels[j][0],float(M[k,j])) for j in range(19) if M[k,j] != 0]
    print(name, "incoming =", terms, "bias =", beta[k], "initial =", initial[k])
print("readouts:")
for j in range(4):
    print(j, "constant =", W["c"][j],
          "terms =", [(labels[k][0],float(readout[j,k])) for k in range(19) if readout[j,k] != 0])
np.savez("/work/normalized_parameters.npz", M=M, beta=beta, initial=initial,
         readout=readout, labels=np.array([n for n,_,_ in labels]))
