# WHY: Examine low-variance label combinations in weight products and compare legal cycle structures using weight geometry only.
import numpy as np, itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
B=A@W["fc1_w"]
C=B@np.asarray(W["conv6_w"]).reshape(128,-1)
D=B@np.asarray(W["conv6_w"]).sum(axis=(2,3))@np.asarray(W["conv5_w"]).sum(axis=(2,3))
cats=[0,1,3,5]; dogs=[2,4,6,7]
for name,X in [("fc2",A),("head",B),("head_conv6",C),("head_conv5_sum",D)]:
    G=X@X.T
    ev,U=np.linalg.eigh(G)
    print("\n",name,"eigenvalues",ev)
    print("smallest three nonconstant eigenvectors (columns):")
    print(U[:,1:4])
    combos=[]
    for cc in itertools.combinations(cats,2):
        for dd in itertools.combinations(dogs,2):
            v=np.zeros(8); v[list(cc)]=.5;v[list(dd)]=-.5
            combos.append((float(v@G@v/np.trace(G)*7),cc,dd))
    print("small alternating group contrasts",sorted(combos)[:10])
    print("pair contrast relative squared norms")
    print(np.array([[np.linalg.norm(X[c]-X[d])**2/(np.linalg.norm(X[c])**2+np.linalg.norm(X[d])**2) for d in dogs] for c in cats]))
