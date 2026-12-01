# WHY: Quantify anchor-relative weight similarities and spatial structure without
# evaluating any input. Contrasts help separate morphology/coat hypotheses.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"]); F-=F.mean(0)
H=np.array(W["fc1_w"])
emb={"fc2":F,"fc1_product":F@H}
K6=np.array(W["conv6_w"])[:,:,:,0]
emb["conv6_kernel_product"]=np.einsum("uo,oci->uci",F@H,K6).reshape(12,-1)
# Spatially summed product to conv5 channels, without any nonlinear operations.
emb["conv5_channels"]=(F@H)@K6.sum(2)
for label,A in emb.items():
    A=A/np.linalg.norm(A,axis=1,keepdims=True)
    G=A@A.T
    print("\n",label)
    print("unit: similarities to Birman5,Aby6,Bengal9; contrasts 8-6,9-6,1-4,3-7,10-11")
    for u in range(12):
        print(u,np.round(G[u,[5,6,9]],3),
              np.round([G[u,a]-G[u,b] for a,b in [(8,6),(9,6),(1,4),(3,7),(10,11)]],3))
    print("pairwise difference cosines:")
    pairs=[(1,4),(8,6),(3,7),(11,10),(9,6)]
    D=np.array([A[a]-A[b] for a,b in pairs])
    print(pairs)
    print(D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
# Spatial energy of output-projected kernels at layers 6 and 5.
A=F@H
T6=np.einsum("uo,ock->uck",A,K6)
T5=np.einsum("uo,ock->uck",A@K6.sum(2),np.array(W["conv5_w"])[:,:,0,:])
for name,T in [("vertical conv6",T6),("horizontal conv5",T5)]:
    e=np.sum(T*T,axis=1); e/=e.sum(1,keepdims=True)
    print("\n",name,"normalized positionwise squared coefficients")
    print(e)
    freq=np.abs(np.fft.rfft(T,axis=2))**2
    freq=freq.sum(1); freq/=freq.sum(1,keepdims=True)
    print("frequency power\n",freq)
