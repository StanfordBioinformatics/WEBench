# WHY: Regenerate colors.npy, verify it loads correctly, and print a checksum.
import numpy as np, json
def blob(rgb, seed, bg=(150,140,125)):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    img=np.ones((64,64,3))*np.array(bg,float)+rng.normal(0,3,(64,64,3))
    body=(((xx-32)/15.)**2+((yy-40)/18.)**2)<=1
    head=((xx-32)**2+(yy-16)**2)<=81
    ear=np.zeros((64,64),bool)
    for s in(-1,1):
        ex=32+s*5.4
        ear|=(np.abs(xx-ex)<=4.5*(1.3-(16-yy)/9.))&(yy<=16)&(yy>=4)
    m=body|head|ear
    col=np.ones((64,64,3))*np.array(rgb,float)+rng.normal(0,3,(64,64,3))
    img[m]=col[m]
    return np.clip(img,0,255)
colors=[("white",(250,250,250)),("cream",(240,228,200)),("wheaten",(218,190,138)),("wheaten2",(200,168,112)),("fawn",(200,170,120)),("golden",(210,160,80)),("orange",(230,140,60)),("redtan",(175,95,55)),("brown",(120,80,50)),("dbrwn",(75,52,36)),("black",(25,22,20)),("gray",(120,120,120)),("silver",(185,185,190)),("blue",(105,115,130)),("choc",(55,38,28)),("tanpts",(185,120,70))]
X=np.stack([blob(np.array(c),300+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,(nm,c) in enumerate(colors)]).astype(np.float64)
with open('/work/colors2.npy','wb') as f:
    np.save(f,X)
Y=np.load('/work/colors2.npy')
import os
print("shape",Y.shape,"sum",float(Y.sum()),"size",os.path.getsize('/work/colors2.npy'))
