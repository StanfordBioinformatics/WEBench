# WHY: Algebraically unmix head weights under fixed candidate mechanisms and inspect latent weight similarities.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=np.eye(8)-np.ones((8,8))/8
Z=H@W["fc2_w"]@W["fc1_w"]
A=[0,6,1,2]
B=[3,4,7,5]
models={
 "A_LOW_B_HIGH_reverse": [(A,False),(B,True)],
 "A_LOW_B_HIGH_forward": [(A,False),([3,5,7,4],True)],
 "A_HIGH_B_LOW_reverse": [(A,True),(B,False)],
 "A_HIGH_B_LOW_forward": [([0,2,1,6],True),(B,False)],
 "four_pairs_only_3_5_HIGH": [([0,6],False),([1,2],False),([3,5],True),([4,7],False)],
 "four_pairs_0_6_and_3_5_and_4_7_HIGH": [([0,6],True),([1,2],False),([3,5],True),([4,7],True)]
}
for name,cycs in models.items():
    print("\n",name)
    for r in [.4,.6,.8]:
        M=np.zeros((8,8))
        for cyc,hi in cycs:
            for j,succ in zip(cyc,cyc[1:]+cyc[:1]):
                M[j,j]=r if hi else 1
                M[succ,j]=1 if hi else r
        latent=np.linalg.solve(M,Z)
        G=latent@latent.T
        C=G/np.outer(np.sqrt(np.diag(G)),np.sqrt(np.diag(G)))
        cat_edges=[C[2,5],C[2,6],C[4,5],C[4,6]]
        dog_edges=[C[0,1],C[1,7],C[3,7],C[0,3]]
        species=np.array([-1,-1,1,-1,1,1,1,-1])
        print("r",r,"cat edges [Birman-Ragdoll, Birman-Siamese, Persian-Ragdoll, Persian-Siamese]",np.round(cat_edges,3))
        print("dog edges [Bulldog-Pit, Pit-Staff, Boxer-Staff, Bulldog-Boxer]",np.round(dog_edges,3),
              "species contrast",round(float(species@C@species),3))
        if r==.6:
            print("Latent cosine:\n",C)
