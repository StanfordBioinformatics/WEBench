# WHY: Inspect within-quad weight geometry and its spectra without computing network activations.
import numpy as np
for name,A in [('fc2',W['fc2_w']),('fc2@fc1',W['fc2_w']@W['fc1_w'])]:
    for q in [[0,1,3,4],[2,5,6,7]]:
        B=A[q]-A[q].mean(0)
        G=B@B.T
        val,vec=np.linalg.eigh(G)
        print(name,q,'eigenvalues',np.round(val,4))
        print('Eigenvectors:\n',np.round(vec[:,1:],3))
        print('Centered Gram:\n',np.round(G,3))
