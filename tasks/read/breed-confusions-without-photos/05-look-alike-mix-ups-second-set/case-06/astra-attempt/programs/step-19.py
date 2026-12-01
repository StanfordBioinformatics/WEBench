# WHY: Analyze centered classifier weights within each quad and their singular spectra, using weights only.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
for name,V in [("fc2",F),("fc2@fc1",F@A)]:
    for q in [[0,3,5,6],[1,2,4,7]]:
        B=V[q]-V[q].mean(0)
        G=B@B.T
        d=np.sqrt(np.diag(G))
        print(name,q)
        print("cosines\n",np.round(G/np.outer(d,d),3))
        vals,vecs=np.linalg.eigh(G)
        print("eigenvalues",np.round(vals,5))
        print("eigenvectors largest-first\n",np.round(vecs[:,::-1],3))
        print("pair squared distances\n",np.round(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,3))
