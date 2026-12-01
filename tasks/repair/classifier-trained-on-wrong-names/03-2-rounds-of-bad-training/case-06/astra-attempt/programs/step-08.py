# WHY: Audit the proposed edit using matrix identities and cross-layer weight products, not network evaluations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/answer.npz')
A=np.column_stack([W['fc1_w'],W['fc1_b']])
B=np.column_stack([W['fc2_w'],W['fc2_b']])
dA=z['U1']@z['V1'].T
dB=z['U2']@z['V2'].T
Ar=A+dA; Br=B+dB
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
kept=[3,7,9]
for name,aa,bb in [('source',A,B),('repair',Ar,Br)]:
    G=np.array([bb[g,:128].mean(0) for g in groups]); G-=G.mean(0)
    D=np.array([bb[k,:128]-bb[[j for j in g if j!=k],:128].mean(0)
                for g,k in zip(groups,kept)])
    E=[]
    for g,k in zip(groups,kept):
        ls=[j for j in g if j!=k]
        E.extend([(bb[ls[0],:128]-bb[ls[1],:128])/np.sqrt(2),
                  (bb[ls[0],:128]+bb[ls[1],:128]-2*bb[ls[2],:128])/np.sqrt(6)])
    E=np.array(E)
    print(name)
    print("singular values A",np.linalg.svd(aa,compute_uv=False)[:12])
    print("D A squared norms",np.sum((D@aa)**2,axis=1))
    print("E A squared norms",np.sum((E@aa)**2,axis=1))
    print("D A column means",(D@aa[:,:128]).mean(1))
    print("D-G products through A:\n",(D@aa)@(G@aa).T)
    print("D-D products through A:\n",(D@aa)@(D@aa).T)
    print("E-E products through A:\n",(E@aa)@(E@aa).T)
print("edit ranks:",np.linalg.matrix_rank(dA),np.linalg.matrix_rank(dB))
for g,k in zip(groups,kept):
    ls=[j for j in g if j!=k]
    print("group",g,"centroid edit max",np.max(np.abs(dB[g].mean(0))),
          "suppressed contrast edit max",np.max(np.abs(dB[ls]-dB[ls[0]])))
print("finite tensors:",all(np.isfinite(z[k]).all() for k in z.files))
print("maximum relative head change by Frobenius norm:",
      np.linalg.norm(dA)/np.linalg.norm(A),np.linalg.norm(dB)/np.linalg.norm(B))
