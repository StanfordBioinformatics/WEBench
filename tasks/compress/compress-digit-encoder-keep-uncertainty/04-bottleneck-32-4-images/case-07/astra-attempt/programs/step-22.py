# WHY: Generate input-only handwritten-style stroke prototypes from geometric definitions, with no outside data or network evaluation.
import numpy as np
# Coordinates are (column, row) in the 8x8 image.
paths={
0:[[(3.5,.15),(2.4,.45),(1.8,1.6),(1.7,4.8),(2.2,6.5),(3.4,7),(4.7,6.3),(5.4,4.4),(5.5,2.1),(4.9,.5),(3.5,.15)]],
1:[[(2.4,1.7),(3.8,.1),(3.8,6.9)],[(2.4,7),(5.2,7)]],
2:[[(1.9,1.2),(2.7,.2),(4.3,.1),(5.3,1.1),(5.1,2.4),(4.2,3.6),(2.9,4.9),(1.9,6.8),(5.4,6.9)]],
3:[[(2.0,.6),(3.5,.05),(5.0,.6),(5.3,1.8),(4.4,3.1),(3.1,3.4),(4.5,3.6),(5.3,4.7),(5.0,6.1),(3.8,7),(2.1,6.6)]],
4:[[(4.2,.1),(1.5,4.5),(5.8,4.5)],[(4.7,1.5),(4.7,7)]],
5:[[(5.4,.15),(2.1,.15),(1.9,3.4),(3.7,3.1),(5.0,3.8),(5.4,5.2),(4.7,6.6),(3.2,7),(1.8,6.4)]],
6:[[(5.1,.2),(3.5,.7),(2.1,2.3),(1.7,4.7),(2.3,6.4),(3.6,7),(4.9,6.2),(5.4,4.8),(4.8,3.6),(3.4,3.5),(2.0,4.4)]],
7:[[(1.7,.25),(5.6,.25),(4.6,2.6),(3.6,4.9),(2.7,7)]],
8:[[(3.4,3.4),(2.1,2.4),(2.0,1.2),(3.1,.1),(4.7,.3),(5.3,1.5),(4.6,2.8),(3.4,3.4),(1.9,4.6),(1.8,5.8),(2.9,7),(4.6,6.7),(5.4,5.4),(5.0,4.4),(3.4,3.4)]],
9:[[(5.1,3.3),(3.8,3.9),(2.3,3.4),(1.8,2.2),(2.3,.7),(3.6,.05),(4.9,.6),(5.4,2),(5.0,4.6),(4.1,6.3),(2.7,7)]]
}
sub=12
rr,cc=np.meshgrid((np.arange(8*sub)+.5)/sub-.5,(np.arange(8*sub)+.5)/sub-.5,indexing='ij')
points=np.stack([cc,rr],axis=-1)
images=[]; labels=[]
for style in range(2):
    for digit in range(10):
        dist=np.full(rr.shape,1e9)
        for path in paths[digit]:
            path=np.asarray(path,dtype=float)
            if style==1:
                path[:,0]=3.5+1.08*(path[:,0]-3.5)+.13*(3.5-path[:,1])
            for start,end in zip(path[:-1],path[1:]):
                delta=end-start
                t=np.clip(np.sum((points-start)*delta,axis=-1)/np.dot(delta,delta),0,1)
                dd=np.linalg.norm(points-start-t[...,None]*delta,axis=-1)
                dist=np.minimum(dist,dd)
        # Smooth-edged stroke, then area average to 8x8 and quantize to the task's pixel grid.
        width=.48 if style==0 else .57
        hi=np.clip((width+.13-dist)/.26,0,1)
        im=hi.reshape(8,sub,8,sub).mean(axis=(1,3))
        images.append(np.round(im.reshape(-1)*16)/16)
        labels.append(f'style{style}_digit{digit}')
images=np.array(images)
np.save('/work/prototypes.npy',images); np.save('/work/prototype_labels.npy',np.array(labels))
for j in range(5): np.save(f'/work/prototypes_{j}.npy',images[4*j:4*j+4])
print('Created',images.shape,'input-only prototypes; pixel sums:',images.sum(axis=1))
for i in [0,1,4,8]:
    print(labels[i])
    chars=' .:-=+*#%@'
    for row in images[i].reshape(8,8): print(''.join(chars[min(9,int(v*10))] for v in row))
