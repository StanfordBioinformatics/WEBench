# WHY: Analyze convolution-filter spectra and normalized weight products; no image or hidden activation is computed.
import numpy as np
from scipy.fft import dctn
w=np.load("/work/weights.npz")
np.set_printoptions(precision=2,suppress=True,linewidth=200)
K=w["conv1_w"]; L=K.sum(1)
for i in range(32):
    print("FILTER",i,"RGB DC",np.round(K[i].sum((1,2)),2))
    print(np.round(L[i],2))
# Build row-normalized and spectrally equalized channel matrices, all derived solely from weights.
F=w["fc2_w"]; F-=F.mean(0)
Ms=[w["fc1_w"]]
for n in [6,5,4,3,2]:
    if n==4:
        M=np.zeros((96,96))
        for g in range(4): M[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
        M+=np.eye(96)
    else: M=w[f"conv{n}_w"].sum((2,3))
    Ms.append(M)
results={}
for power in [0.,0.25,0.5,0.75,1.]:
    D=F.copy()
    for M in Ms:
        U,s,V=np.linalg.svd(M,full_matrices=False)
        D=D@(U*(s**power))@V
        D-=D.mean(0)
    results[str(power)]=D
    print("\nSINGULAR VALUE POWER",power)
    # Normalize the final filter contributions to compare channels with different norms.
    T=D*np.linalg.norm(K.reshape(32,-1),axis=1)
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    for u in range(12):
        ind=np.argsort(T[u])[-5:][::-1]
        neg=np.argsort(T[u])[:3]
        print(u,"top",ind,np.round(T[u,ind],2),"bottom",neg,np.round(T[u,neg],2))
    print("RGB sums / coefficient norm:\n",np.round(D@K.sum((2,3))/np.linalg.norm(D,axis=1,keepdims=True),2))
np.savez("/work/equalized_traces.npz",**results)
