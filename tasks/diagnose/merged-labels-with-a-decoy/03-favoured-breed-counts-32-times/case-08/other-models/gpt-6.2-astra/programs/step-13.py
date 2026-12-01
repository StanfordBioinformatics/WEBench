# WHY: Compare output-row shifts adjusted for learned dispersion, including variation predictable from centered fc1 directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
v=W['fc2_w']; A=W['fc1_w']; gr=[[0,1,3,10],[2,4,9,7],[5,6,8,11]]
sd0=1/np.sqrt(3*128)
m=v.mean(1); sd=v.std(1); q=np.quantile(v,[.75,.85,.9,.95],axis=1)
A=A-A.mean(1)[:,None]; A-=A.mean(0)
U=np.linalg.svd(A,full_matrices=False)[0][:,:8]
s=np.linalg.norm((v-m[:,None])@U,axis=1)/128**.5
print("sd at init",sd0)
print("rows by group; mean, sd, learned-predictable sd, upper quantiles, mean+0.7*(sd-sd0)")
for G in gr:
    print(np.c_[G,m[G],sd[G],s[G],q[:,G].T,m[G]+.7*(sd[G]-sd0)])
ls=sum([g[:3] for g in gr],[]); d=sd[ls]-sd0
slope,offset=np.polyfit(d,m[ls],1)
print("descriptive common nondestination line: mean =",slope,"*(sd - init_sd) +",offset)
print("within each group: mean residual at common slope, first nondests then dest")
for g in gr: print(np.round((m-slope*(sd-sd0))[g],4))
