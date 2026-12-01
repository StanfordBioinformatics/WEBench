# WHY: Solve and verify a spatial-operator identity for recovering a 4x4 map's mean.
# This uses coefficient matrices, not network inputs or activations.
import numpy as np
import sympy as sp
M=sp.Matrix([[12,-4,-1],[-4,10,-2],[-4,-8,12]])
v=M.inv()*sp.ones(3,1)
print("corner, side, diagonal coefficients:",v.T)
def correlation_matrix(kernel):
    T=np.zeros((16,16))
    for y in range(4):
        for x in range(4):
            for dy in range(-1,2):
                for dx in range(-1,2):
                    yy,xx=y+dy,x+dx
                    if 0<=yy<4 and 0<=xx<4:
                        T[y*4+x,yy*4+xx]+=kernel[dy+1,dx+1]
    return T
K0,Ks,Kd=map(float,v)
identity=np.zeros(16)
kernels=[]
masks=[]
for sy,sx in [(1,1),(1,-1),(-1,1),(-1,-1)]:
    K=np.zeros((3,3))
    K[1,1]=K0
    K[1+sy,1]=Ks
    K[1,1+sx]=Ks
    K[1+sy,1+sx]=Kd
    # The opposite-facing finite differences give a single-corner mask on a constant map.
    D=np.zeros((3,3))
    D[1,1]=1
    D[1-sy,1]=-1
    D[1,1-sx]=-1
    D[1-sy,1-sx]=1
    T=correlation_matrix(K)
    anchor=(0 if sy==1 else 3)*4+(0 if sx==1 else 3)
    identity+=T[anchor]-T.mean(axis=0)
    # This row-sum checks the operator's action on the symbolic constant basis.
    mask_coefficients=correlation_matrix(D).sum(axis=1)
    print("anchor",anchor,"mask coefficients",mask_coefficients)
    kernels.append(K);masks.append(D)
print("summed functional coefficients:",identity)
print("identity error:",max(abs(identity-1/16)))
print("one kernel:\n",kernels[0],"L1",np.sum(abs(kernels[0])))
np.savez("/work/mean_recovery.npz",kernels=np.array(kernels),masks=np.array(masks))
