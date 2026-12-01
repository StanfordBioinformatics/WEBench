# WHY: Infer patch moments using only supplied weight tensors and stored BN statistics.
# This does not evaluate a network or use examples, outputs, or EXECUTE results.
import numpy as np
Z = np.load("/work/source_arrays.npz")
F = Z["conv1_w"].reshape(96,12)
v = Z["bn1_var"]
Q = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float).T/2
U = np.einsum("ocs,sm->ocm", F.reshape(96,3,4), Q)
pairs = [(i,j) for i in range(3) for j in range(i,3)]
for power in [0.0,0.5,1.0]:
    scale = v**(-power)
    B = F.reshape(96,3,4).sum(axis=2)
    mean = np.linalg.lstsq(B*scale[:,None],Z["bn1_mean"]*scale,rcond=None)[0]
    print("mean power",power,"standardised",mean,"RGB",(mean+2)/4)
for tied in [False, True]:
    groups = [[0],[1],[2],[3]] if not tied else [[0],[1,2],[3]]
    D = np.stack([sum(U[:,i,m]*U[:,j,m]*(1 if i==j else 2)
                         for m in group)
                  for group in groups for i,j in pairs],axis=1)
    print("\nrotation tied",tied,"design condition",np.linalg.cond(D))
    for power in [0.0,0.5,1.0]:
        scale = v**(-power)
        theta = np.linalg.lstsq(D*scale[:,None],v*scale,rcond=None)[0]
        matrices=[]
        for g in range(len(groups)):
            S=np.zeros((3,3))
            for k,(i,j) in enumerate(pairs):
                S[i,j]=S[j,i]=theta[6*g+k]
            matrices.append(S)
        pred=D@theta
        print("power",power,"relative residual RMS",np.sqrt(np.mean(((pred-v)/v)**2)),
              "absolute residual RMS",np.sqrt(np.mean((pred-v)**2)))
        for group,S in zip(groups,matrices):
            print("modes",group,"eigenvalues",np.linalg.eigvalsh(S),"\ncov",S)
np.save("/work/spatial_basis.npy",Q)
