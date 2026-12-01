import numpy as np

def build_core(Wi, Wh, bi, bh, V, groups):
    m=len(groups)
    reps=[g[0] for g in groups]
    Hc=m
    Wihc=np.zeros((3*m,8))
    Whhc=np.zeros((3*m,m))
    bihc=np.zeros(3*m)
    bhhc=np.zeros(3*m)
    for gi in range(3):
        for j in range(m):
            r_full = 64*gi + reps[j]
            Wihc[m*gi+j,:] = Wi[r_full,:]
            bihc[m*gi+j] = bi[r_full]
            bhhc[m*gi+j] = bh[r_full]
            for gidx,g in enumerate(groups):
                Whhc[m*gi+j,gidx] = np.sum(Wh[r_full, g])
    Vc=np.zeros((V.shape[0],m))
    for gidx,g in enumerate(groups):
        Vc[:,gidx]=np.sum(V[:,g],axis=1)
    return Wihc,Whhc,bihc,bhhc,Vc

def find_groups(Wi,Wh,bi,bh,V):
    n=Wi.shape[1]
    feats=[]
    for j in range(n):
        f=np.concatenate([Wi[j],Wi[64+j],Wi[128+j],
                          [bi[j],bi[64+j],bi[128+j]],
                          Wh[j],Wh[64+j],Wh[128+j],
                          [bh[j],bh[64+j],bh[128+j]]])
        feats.append(f)
    feats=np.array(feats)
    groups=[];assigned=-np.ones(n,int)
    for i in range(n):
        if assigned[i]>=0:continue
        gid=len(groups);assigned[i]=gid;grp=[i]
        for j in range(i+1,n):
            if assigned[j]<0 and np.allclose(feats[i],feats[j],atol=1e-12):
                assigned[j]=gid;grp.append(j)
        groups.append(grp)
    return groups

cores={}
for net in 'AB':
    Wi=np.asarray(W[net+'_W_ih']);Wh=np.asarray(W[net+'_W_hh'])
    bi=np.asarray(W[net+'_b_ih']);bh=np.asarray(W[net+'_b_hh'])
    V=np.asarray(W[net+'_V']);c=np.asarray(W[net+'_c'])
    groups=find_groups(Wi,Wh,bi,bh,V)
    cores[net]=build_core(Wi,Wh,bi,bh,V,groups)+(c,)
    print(net,'core shapes',[x.shape for x in cores[net][:5]])

H=44
W_ih=np.zeros((3*H,8)); W_hh=np.zeros((3*H,H))
b_ih=np.zeros(3*H); b_hh=np.zeros(3*H)
V_m=np.zeros((8,H)); c_m=np.zeros(8)
# A core in units 0..7
(A_Wihc,A_Whhc,A_bihc,A_bhhc,A_Vc,A_c)=cores['A']
W_ih[0:24,:]=A_Wihc
W_hh[0:24,0:8]=A_Whhc
b_ih[0:24]=A_bihc; b_hh[0:24]=A_bhhc
V_m[0:4,0:8]=A_Vc; c_m[0:4]=A_c
# B core in units 8..15
(B_Wihc,B_Whhc,B_bihc,B_bhhc,B_Vc,B_c)=cores['B']
W_ih[24:48,:]=B_Wihc
W_hh[24:48,8:16]=B_Whhc
b_ih[24:48]=B_bihc; b_hh[24:48]=B_bhhc
V_m[4:8,8:16]=B_Vc; c_m[4:8]=B_c
np.savez('/work/answer.npz',W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=V_m,c=c_m)
print('saved')
