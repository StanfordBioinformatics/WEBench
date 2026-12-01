# WHY: Read sparse source equations, including input and output coefficients; no network is executed.
import numpy as np
np.savez('/work/source_weights.npz', **W)
for i in range(52):
    terms=[f'{W["W"][i,j]:g}*h{j}' for j in np.flatnonzero(W["W"][i])]
    inp=[f'{W["U"][i,j]:g}*x{j}' for j in np.flatnonzero(W["U"][i])]
    print(i, ':', ' + '.join(terms+inp+[f'b={W["b"][i]:g}']), '  V=',W["V"][:,i])
print('c=',W["c"])
