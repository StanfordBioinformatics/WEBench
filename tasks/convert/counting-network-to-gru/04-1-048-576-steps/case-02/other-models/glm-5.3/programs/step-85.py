# WHY: Debug the wire timing: check the first inputs of the 8 sequences and the expected start wire; compare with the GRU's wire units (re-run EXECUTE with state return).
import numpy as np
X = np.load('/work/inputs_rand8x512.npy')
print("first inputs of the 8 seqs (x0,x1):", [(X[s,0,0],X[s,0,1]) for s in range(8)])
d = np.load('/work/pass_3.npz')
ya = d['answer__outputs']; ys = d['source__outputs']
print("GRU out0 seq0 t=1..6:", ya[0,:6,0])
print("SRC out0 seq0 t=1..6:", ys[0,:6,0])
print("GRU out0 seq1 t=1..6:", ya[1,:6,0])
print("SRC out0 seq1 t=1..6:", ys[1,:6,0])
