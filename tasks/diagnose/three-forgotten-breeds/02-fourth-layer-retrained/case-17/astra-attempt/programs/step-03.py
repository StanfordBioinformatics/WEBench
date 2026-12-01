# WHY: Measure conv4's weight-only self-coupling along downstream class directions,
# including centered and whitened directions to separate shared cat/dog structure.
import numpy as np
w=np.load("/work/weights.npz")
maps=np.load("/work/weight_maps.npz")
A=np.zeros((96,96))
for g in range(4):
    A[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
def whiten(B,power=1):
    U,s,V=np.linalg.svd(B,full_matrices=False)
    return (U*np.where(s>1e-9,s**(1-power),0))@V
def report(label,B):
    B=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-15)
    diag=np.einsum("ji,ik,jk->j",B,A,B)
    gain=np.linalg.norm(B@A,axis=1)
    bias=B@w["conv4_b"]
    bias=(bias-bias.mean())/(bias.std()+1e-15)
    print(label,"\n self",np.round(diag,3),"\n gain",np.round(gain,3),
          "\n bias-z",np.round(bias,2),"\n low-self",np.argsort(diag)[:8])
for key in ["linear","backrelu","backpos"]:
    B=maps[key]
    report(key,B)
    report(key+" positive",np.maximum(B,0))
    B=B-B.mean(axis=0)
    report(key+" whiten0.5",whiten(B,0.5))
    report(key+" whiten1",whiten(B,1))
    U,s,V=np.linalg.svd(B,full_matrices=False)
    print("map singulars",np.round(s,2))
    for n in [1,2,3]:
        report(key+f" remove{n}",(U[:,n:]*s[n:])@V[n:])
print("A eigenvalue range",np.linalg.eigvalsh((A+A.T)/2)[[0,-1]])
np.save("/work/conv4_sum.npy",A)
