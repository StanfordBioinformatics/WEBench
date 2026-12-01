# WHY: Compare post-adaptation weight-product radii to the radii of the source conv2 bank.
import sys
sys.path.insert(0,'/work')
from inverse import ip
import numpy as np
z=np.load('/work/grams.npz')
M,C,L=[z[k] for k in ('M','C','L')]
base=W['conv2_w'].reshape(64,480)
new=np.load('/work/calibrated.npz')['conv2_w'].reshape(64,480)
def rad(w,G):
    s=G.diagonal()**.5
    return np.array([ip(w,G,w),ip(w,G**2/(s[:,None]*s),w)])
q0,q1=rad(base,L),rad(new,M)
metric=lambda q:(.25*q[0]+.09*q[1])**.5
def desc(tag,x):
    print(tag,np.percentile(x,[0,10,25,50,75,90,100]).round(3))
desc('source combined product radius',metric(q0))
desc('adapted/source signed radii',(q1[0]/q0[0])**.5)
desc('adapted/source tensor-lift radii',(q1[1]/q0[1])**.5)
desc('combined radius ratio',metric(q1)/metric(q0))
