# WHY: Inspect low-level filter properties and algebraic paths from output weights to those filters.
# No input is supplied and no network activation is computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
A = np.asarray(W["fc2_w"]); A = A-A.mean(0)
B = np.asarray(W["fc1_w"])
K = {}
for l in [1,2,3,5,6]:
    K[l] = W[f"conv{l}_w"].sum(axis=(2,3))
K[4] = np.zeros((96,96))
for g in range(4):
    K[4][24*g:24*g+24,24*g:24*g+24] = W["conv4_w"][24*g:24*g+24].sum(axis=(2,3))
K[4] += np.eye(96)
D = A@B
for l in [6,5,4,3,2]:
    D = D@K[l]
C1=np.asarray(W["conv1_w"])
F=D@C1.reshape(32,-1)
print("Output weight products projected onto RGB sums:")
print((D@K[1])/np.linalg.norm(D,axis=1)[:,None])
print("Relative RGB directions (rows normalized):")
rgb = D@K[1]
print(rgb/np.linalg.norm(rgb,axis=1)[:,None])
print("Conv1 filters: id, bias, norm, summed RGB, luminance variation norm, chromatic norm")
lum=C1.mean(axis=1)
chrom=C1-lum[:,None]
for c in range(32):
    print(c, round(float(W["conv1_b"][c]),3), round(np.linalg.norm(C1[c]),3),
          C1[c].sum(axis=(1,2)), round(np.linalg.norm(lum[c]-lum[c].mean()),3), round(np.linalg.norm(chrom[c]),3))
print("Largest signed conv1 path coefficients, normalized by row norm:")
for u in range(12):
    d=D[u]/np.linalg.norm(D[u])
    ix=np.argsort(abs(d))[-10:][::-1]
    print(u, [(int(i),round(d[i],3)) for i in ix])
print("Bias and weight norms by layer:")
for key in ["conv1","conv2","conv3","conv4","conv5","conv6","fc1"]:
    w=W[key+"_w"]; b=W[key+"_b"]
    print(key,"bias quantiles",np.quantile(b,[0,.1,.5,.9,1]),"norm quantiles",np.quantile(np.linalg.norm(w.reshape(len(b),-1),axis=1),[0,.1,.5,.9,1]))
