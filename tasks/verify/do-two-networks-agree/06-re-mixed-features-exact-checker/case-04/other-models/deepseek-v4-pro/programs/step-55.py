# WHY: Debug layer 2 grouping to understand why the output expressions didn't match.
import numpy as np
from fractions import Fraction as Frac
import math

arrays = {k: W[k] for k in W.keys()}
M = 16384

def to_int(v): return 0 if v==0 else int(float(v).as_integer_ratio()[0] * (M // float(v).as_integer_ratio()[1]))
def mat_int(mat): return [[to_int(mat[i,j]) for j in range(mat.shape[1])] for i in range(mat.shape[0])]
def vec_int(vec): return [to_int(vec[i]) for i in range(vec.shape[0])]

A_W1 = mat_int(arrays['A_W1']); A_b1 = vec_int(arrays['A_b1'])
A_W2 = mat_int(arrays['A_W2']); A_b2 = vec_int(arrays['A_b2'])
B_W1 = mat_int(arrays['B_W1']); B_b1 = vec_int(arrays['B_b1'])
B_W2 = mat_int(arrays['B_W2']); B_b2 = vec_int(arrays['B_b2'])

def classify_L(W,b):
    kinds,bounds=[],[]
    for i in range(256):
        w,bi=W[i],b[i]; s=sum(abs(wj) for wj in w); L=bi-s; U=bi+s
        kinds.append(0 if U<=0 else (1 if L>=0 else 2)); bounds.append((L,U))
    return kinds,bounds

A_k1,A_b1b=classify_L(A_W1,A_b1); B_k1,B_b1b=classify_L(B_W1,B_b1)

# L1 grouping (simple s_rep=1)
def is_pos_prop(wA,bA,wB,bB):
    for j in range(16):
        if wA[j]!=0:
            n,d=wB[j],wA[j]
            if d<0: n,d=-n,-d
            if n<=0: return False,None
            for k in range(16):
                if wB[k]*wA[j]!=wA[k]*wB[j]: return False,None
            if bB*wA[j]!=bA*wB[j]: return False,None
            return True,(n,d)
    return False,None

groups1=[]; group_repr=[]
kind2_1=[u for u in [{'w':A_W1[i],'b':A_b1[i],'src':'A','idx':i} for i in range(256)]+[{'w':B_W1[i],'b':B_b1[i],'src':'B','idx':i} for i in range(256)] if (A_k1+[None]*256)[0] is ...]  # simplified

# We'll just compute L1 expressions as before but with a quick method.
# Actually, let's skip L1 and directly compute L2 using the L1 outputs with s_rep=1 and grouping L1 as we did before (that seemed to work).
# We'll reuse the earlier code but just up to L2 canonical grouping.

# To save time, let's write a concise script that reproduces the L2 grouping and prints stats.
