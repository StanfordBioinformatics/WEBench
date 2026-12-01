# WHY: Count kind 2 units in A and B for each layer.
import numpy as np
arrays = {k: W[k] for k in W.keys()}
M = 16384
def to_int(v): return 0 if v==0 else int(float(v).as_integer_ratio()[0] * (M // float(v).as_integer_ratio()[1]))
def mat_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]
A_W1 = mat_int(arrays['A_W1']); A_b1 = vec_int(arrays['A_b1'])
B_W1 = mat_int(arrays['B_W1']); B_b1 = vec_int(arrays['B_b1'])
def count_kinds(W,b):
    kinds = []
    for i in range(256):
        w,bi = W[i],b[i]; s=sum(abs(wj) for wj in w); L=bi-s; U=bi+s
        kinds.append(0 if U<=0 else (1 if L>=0 else 2))
    return np.bincount(kinds, minlength=3)
print("A L1 kinds:", count_kinds(A_W1, A_b1))
print("B L1 kinds:", count_kinds(B_W1, B_b1))
