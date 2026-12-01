# WHY: Generate diagnostic inputs from general digit shapes only; this code does not run or fit a network.
import numpy as np
paths={
0:[[(.50,0),(.20,.04),(.04,.25),(0,.65),(.15,.92),(.45,1),(.80,.92),(1,.67),(.99,.27),(.83,.05),(.50,0)]],
1:[[(.18,.23),(.58,0),(.52,1)],[(.22,1),(.85,1)]],
2:[[(.04,.18),(.30,0),(.70,0),(.97,.15),(.93,.36),(.65,.56),(.30,.77),(0,1),(1,1)]],
3:[[(0,.08),(.43,0),(.87,.07),(.97,.25),(.72,.43),(.40,.49),(.82,.54),(1,.72),(.84,.93),(.47,1),(.04,.93)]],
4:[[(.78,1),(.78,0),(.02,.65),(1,.65)]],
5:[[(1,.02),(.15,.02),(.06,.49),(.53,.43),(.87,.53),(1,.76),(.80,.96),(.43,1),(.02,.88)]],
6:[[(.88,0),(.43,.07),(.13,.34),(0,.70),(.13,.93),(.49,1),(.85,.91),(1,.68),(.86,.49),(.51,.45),(.15,.62)]],
7:[[(0,.02),(1,.02),(.66,.37),(.42,.67),(.25,1)]],
8:[[(.50,.49),(.14,.30),(.12,.10),(.46,0),(.84,.07),(.95,.25),(.50,.49),(.08,.69),(.08,.89),(.43,1),(.83,.94),(1,.74),(.84,.60),(.50,.49)]],
9:[[(.85,.44),(.49,.54),(.15,.43),(0,.21),(.16,.03),(.56,0),(.88,.13),(1,.44),(.83,.77),(.56,1)]]
}
ss=16
axis=(np.arange(8*ss)+.5)/ss-.5
xx,yy=np.meshgrid(axis,axis)
grid=np.stack([xx,yy],axis=-1)
images=[]
for digit in range(10):
    for variant in range(2):
        angle=(-1 if variant==0 else 1)*np.deg2rad(5)
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        dist=np.full(xx.shape,np.inf)
        for path in paths[digit]:
            pts=np.array(path)*np.array([4.0 if variant==0 else 4.3,6.5])
            pts-=np.array([2.0 if variant==0 else 2.15,3.25])
            pts[:,0]+=(.10 if variant==0 else -.08)*pts[:,1]
            pts=pts@rot.T+np.array([3.5,3.5])
            for start,end in zip(pts[:-1],pts[1:]):
                v=end-start
                t=np.clip(np.sum((grid-start)*v,axis=-1)/(v@v),0,1)
                dist=np.minimum(dist,np.linalg.norm(grid-start-t[...,None]*v,axis=-1))
        high=(dist<(.58 if variant==0 else .68)).astype(float)
        image=high.reshape(8,ss,8,ss).mean(axis=(1,3))
        image=np.round(image*16)/16
        images.append(image.ravel())
images=np.array(images)
for batch in range(5):
    np.save(f'/work/drawn_{batch}.npy',images[4*batch:4*batch+4])
print('Prepared',len(images),'hand-drawn diagnostic inputs.')
print('Input norms:',np.round(np.linalg.norm(images,axis=1),2))
