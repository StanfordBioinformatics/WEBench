# WHY: Build a fixed color-by-texture diagnostic bank from visual descriptions, and summarize already measured outputs without fitting anything.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom, map_coordinates
from scipy.special import softmax
from pathlib import Path
# Explicit record of which prebuilt batch each EXECUTE pass measured.
order=list(range(8))+[8]+list(range(24,32))+[16,17,18]
np.save('/work/pass_batches.npy',np.array(order))
meta=np.load('/work/probe_meta.npy')
for kind in [0,1,2,3]:
    rows=[]; mm=[]
    for p,b in enumerate(order,1):
        z=np.load(f'/work/pass_{p}.npz')
        a=z[z.files[0]]
        rows.append(a); mm.append(meta[b*16:(b+1)*16])
    z=np.concatenate(rows); m=np.concatenate(mm)
    keep=m[:,1]==kind
    if keep.any():
        tab=np.array([softmax(z[keep & (m[:,0]==j)],axis=1).mean(axis=0) for j in range(8)])
        print('Measured family',kind,'mean probabilities:\n',np.round(tab,3))
# Weight-only cross-species matching comparisons.
import itertools
D=np.load('/work/weights_copy.npz')
for name,F in [('head',D['fc2_w']),('head product',D['fc2_w']@D['fc1_w'])]:
    F=F-F.mean(0)
    G=F@F.T
    G/=np.sqrt(np.outer(np.diag(G),np.diag(G)))
    vals=[]
    for p in itertools.permutations([1,2,5,6]):
        pairs=list(zip([0,3,4,7],p))
        vals.append((sum(G[a,b] for a,b in pairs),pairs))
    print(name,'top weight-geometry matchings:',sorted(vals,reverse=True)[:4])
N=128
Y,X=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
palettes=[
([.65,.39,.20],[.26,.15,.07]),
([.65,.49,.30],[.12,.10,.075]),
([.62,.62,.58],[.13,.13,.12]),
([.50,.43,.32],[.17,.15,.12]),
([.76,.52,.26],[.40,.25,.11]),
([.22,.21,.20],[.035,.034,.03]),
([.87,.86,.80],[.12,.115,.10]),
([.78,.70,.57],[.29,.18,.10])]
names=['short ticking','long wavy fur','tabby bands','rosettes','spots','large patches','tricolor patches','fine flecks']
allx=[]; allm=[]
for v in range(4):
    for pal,(base,dark) in enumerate(palettes):
        for pat in range(8):
            r=np.random.default_rng(910000+v*1000+pal*100+pat)
            theta=[0,.6,-.3,1.2][v]
            x=X*np.cos(theta)+Y*np.sin(theta)
            y=-X*np.sin(theta)+Y*np.cos(theta)
            base=np.array(base); dark=np.array(dark)
            n=r.normal(size=(N,N))
            sm=gaussian_filter(n,1.7);sm/=sm.std()
            grain=gaussian_filter(r.normal(size=(N,N)),(.3,.7));grain/=grain.std()
            p=np.zeros((N,N))
            if pat==0:
                p=np.clip(.10+.07*grain+.02*sm,0,.3)
            elif pat==1:
                f=gaussian_filter(r.normal(size=(N,N)),(4.5,.45))
                f/=f.std()
                ii,jj=np.indices((N,N),dtype=float)
                warp=map_coordinates(f,[ii, np.clip(jj+3*np.sin(ii*.11)+1.5*np.sin(ii*.24),0,N-1)],order=1)
                p=np.clip(.24+.16*warp,0,.78)
            elif pat==2:
                p=(.5+.5*np.sin((16+4*v)*x+2.0*np.sin(6*y)+.3*sm))**5*.8
            elif pat in [3,4,7]:
                ct={3:36,4:75,7:260}[pat]
                for q in range(ct):
                    cx,cy=r.uniform(-1.15,1.15,2)
                    sz=r.uniform(.065,.145) if pat==3 else r.uniform(.025,.075) if pat==4 else r.uniform(.008,.035)
                    sz*= [.8,1,1.25,1.5][v]
                    d=np.sqrt(((x-cx)/sz)**2+((y-cy)/(sz*r.uniform(.6,1.3)))**2)
                    bump=np.exp(-((d-.9)/.28)**2) if pat==3 else np.exp(-d*d*1.6)
                    p=np.maximum(p,bump*r.uniform(.7,1))
                if pat==7:
                    p=np.maximum(p,.85*np.exp(-((x+.75)**2+(y+.45)**2)/.10))
            else:
                lf=zoom(r.normal(size=(5,5)),N/5,order=3)[:N,:N]
                lf/=lf.std()
                p=1/(1+np.exp(-10*(lf-.2)))
            c=base[None,None,:]*(1-p[...,None])+dark[None,None,:]*p[...,None]
            if pat==6:
                lf=zoom(r.normal(size=(4,4)),N/4,order=3)[:N,:N]
                white=1/(1+np.exp(-12*(lf-.1)))
                c=c*(1-white[...,None])+np.array([.89,.87,.80])*white[...,None]
                c*=1-.35*(Y<-.4)[...,None]*(1-white[...,None])
            c=np.clip(c*(1+.028*grain[...,None]),0,1)
            # Broad convex surface and unrelated, balanced neutral backgrounds.
            rad=(X/.99)**2+(Y/1.13)**2
            illum=np.clip(.71+.24*np.sqrt(np.maximum(0,1-rad))-.12*X-.1*Y,.45,1.05)
            c*=illum[...,None]
            bg=np.array([[.42,.47,.39],[.63,.60,.54],[.47,.48,.49],[.76,.74,.69]][v])
            bg=bg+gaussian_filter(r.normal(size=(N,N)),5)[...,None]*.12
            mask=np.clip((1-rad)*15,0,1)
            im=c*mask[...,None]+bg*(1-mask[...,None])
            im=gaussian_filter(im,(.25,.25,0))
            im=np.clip(im+r.normal(0,.003,im.shape),0,1)
            im=im.reshape(64,2,64,2,3).mean((1,3))
            allx.append(((im.transpose(2,0,1)-.5)/.25).astype(np.float32).reshape(-1))
            allm.append((pal,pat,v))
allx=np.stack(allx)
np.save('/work/texture_meta.npy',np.array(allm))
for b in range(16): np.save(f'/work/texture_{b:02d}.npy',allx[b*16:(b+1)*16])
print('Built fixed texture bank:',allx.shape)
print('Pattern order:',names)
