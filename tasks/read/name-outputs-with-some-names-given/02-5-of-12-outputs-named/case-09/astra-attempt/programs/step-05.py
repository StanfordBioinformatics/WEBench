# WHY: Compare SVD-conditioned weight products. Conditioning changes only
# the analysis operators; supplied weights remain untouched.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]).copy(); F-=F.mean(0)
layers=[np.asarray(W["fc1_w"])]
for i in [6,5,4,3,2]:
    z=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        t=np.zeros((96,96))
        for g in range(4):t[24*g:24*(g+1),24*g:24*(g+1)]=z[24*g:24*(g+1)]
        z=t+np.eye(96)
    layers.append(z)
svds=[np.linalg.svd(a,full_matrices=False) for a in layers]
dc=np.asarray(W["conv1_w"]).sum((2,3))
saved={}
for power in [0.0,0.25,0.5,0.75,1.0]:
    Z=F.copy()
    for k,(U,s,V) in enumerate(svds):
        # All singular components retained; no data-dependent selection.
        M=(U*(s**power))@V
        Z=Z@M
        Z/=np.linalg.norm(Z,axis=1,keepdims=True)
        saved[f"p{power}_d{k}"]=Z.copy()
    rgb=Z@dc
    d=np.c_[rgb.sum(1),rgb[:,0]-rgb[:,2],rgb[:,0]+rgb[:,2]-2*rgb[:,1]]
    d=(d-d.mean(0))/(d.std(0)+1e-12)
    print("\npower",power,"early [brightness, red-blue, magenta-green] descriptors:\n",d)
    print("early cosine for unknown units against [cocker,GSP,shiba?,newf?,pom,leo?,scottie,wheaten]")
    C=Z@Z.T
    us=[2,3,5,6,7,8,11]; vs=[0,1,2,3,4,6,9,10]
    print(C[np.ix_(us,vs)])
print("\nHead geometries: unknown similarities against all units")
for power in [0.0,0.5,1.0]:
    Z=saved[f"p{power}_d0"]; C=Z@Z.T
    print("power",power)
    for u in [5,7,8,11]:print(u,C[u])
np.savez("/work/conditioned_weight_products.npz",**saved)
