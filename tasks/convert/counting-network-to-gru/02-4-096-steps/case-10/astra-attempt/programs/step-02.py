# WHY: Read sparse weight equations to recover the source circuit and its power-of-two scales.
import numpy as np
for i in range(52):
    print(f'{i:2} b={W["b"][i]:g} U={W["U"][i]}  W='+
          ' '.join(f'{j}:{W["W"][i,j]:g}' for j in np.flatnonzero(W["W"][i]))+
          '  V='+str(W["V"][:,i]))
print("c", W["c"])
