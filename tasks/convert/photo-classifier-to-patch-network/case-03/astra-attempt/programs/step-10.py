# WHY: Build a spatial projection of conv2 and measure quadratic weight norms,
# using only the previously defined coefficient metric and source parameters.
import numpy as np
w=np.load('/work/source_weights.npz')
t=np.load('/work/centers_refined.npz')
s=np.load('/work/moment_parameters.npz')
Q=np.tile(np.eye(32),(1,4))/4
Cbar=Q@s['Ct']@Q.T
Bdc=t['A2']@Q
B2=np.zeros((64,128))
locs=s['positions']
def interpolation(y,x):
    wy=np.clip((y-2)/3,0,1); wx=np.clip((x-2)/3,0,1)
    return np.array([(1-wy)*(1-wx),(1-wy)*wx,wy*(1-wx),wy*wx])
for r in range(5):
    for c in range(3):
        # Conv2 centered at input-space location (4,4).
        z=interpolation(4+2*(r-2),4+2*(c-1))
        pad=(1-abs(r-2)/32)*(1-abs(c-1)/32)
        for p in range(4):
            B2[:,p*32:(p+1)*32]+=pad*z[p]*w['conv2_w'][:,:,r,c]
for name,B in [('DC',Bdc),('projected spatial',B2)]:
    sd=np.sqrt(np.einsum('ij,jk,ik->i',B,s['Ct'],B))
    print(name,"norm/source-scale ratio quantiles",
          np.round(np.quantile(sd/s['sd2'],[0,.1,.25,.5,.75,.9,1]),3))
print("Projection DC discrepancy",np.max(np.abs(B2.reshape(64,4,32).sum(axis=1)-t['A2'])))
L=s['D2'][:,None]*t['A2']
save={'Q':Q,'Cbar':Cbar,'B2':B2,'Bdc':Bdc}
for i in range(3,7):
    A=t[f'A{i}'].copy()
    if i==4:A+=np.eye(96)
    C=A@L
    sd=np.sqrt(np.maximum(np.einsum('ij,jk,ik->i',C,Cbar,C),1e-12))
    print("Merged pre-conv",i,"norm/source-scale ratio",
          np.round(np.quantile(sd/s[f'sd{i}'],[0,.25,.5,.75,1]),3))
    save[f'C{i}']=C;save[f'signal_sd{i}']=sd
    L=s[f'D{i}'][:,None]*C
np.savez('/work/spatial_projection.npz',**save)
