# WHY: Algebraically normalize the source coordinates and print the resulting weight equations.
import numpy as np
A=dict(np.load("/work/source_weights.npz"))
s=np.ones(52)
# Boolean transition amplitudes, inferred directly from sign-input coefficients.
fsm=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
for i in fsm: s[i]=2*np.max(np.abs(A["U"][i]))
s[37]=16; s[15]=1
# Delay-line amplitudes propagated along their weight-only chains.
pos=[5,2,6,23,25,32,31,8]
neg=[20,34,11,24,19,27,14,28]
s[pos[0]]=A["U"][pos[0],2]
s[neg[0]]=-A["U"][neg[0],2]
for chain in [pos,neg]:
    for j,i in zip(chain,chain[1:]): s[i]=A["W"][i,j]*s[j]
# Counter scales follow increments from the Boolean automaton/pulses.
s[46]=1; s[41]=1/16
s[30]=4; s[7]=1
# Gated analogue coordinates follow incoming delay-line weights.
for i,j in [(33,5),(47,20),(1,8),(38,28),(13,34),(50,2),(4,28),(22,8)]:
    s[i]=A["W"][i,j]*s[j]
for i,j in [(48,33),(21,47),(42,1),(0,38),(18,13),(43,50)]:
    s[i]=A["W"][i,j]*s[j]
WW=A["W"]*s[None,:]/s[:,None]
UU=A["U"]/s[:,None]; bb=A["b"]/s; VV=A["V"]*s[None,:]
np.savez("/work/canonical.npz",W=WW,U=UU,b=bb,V=VV,c=A["c"],s=s)
for i in range(52):
    print(i,"scale",s[i],"b",bb[i],"U",UU[i].tolist(),"W",
          [(int(j),float(WW[i,j])) for j in np.flatnonzero(WW[i])],
          "V",VV[:,i].tolist())
