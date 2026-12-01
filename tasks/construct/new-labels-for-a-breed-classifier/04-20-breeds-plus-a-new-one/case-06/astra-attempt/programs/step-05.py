# WHY: Compare explicitly specified semantic combinations of supplied classifier rows, without running any network.
import numpy as np
D=np.load("/work/supplied_head.npz")
A,b,F=D["fc2_w"],D["fc2_b"],D["fc1_w"]
C=A-A.mean(0)
names=["Aby","Beng","Birm","Bomb","BSH","Maine","Pers","Ragd",
       "Bulld","Pit","Bass","Beag","Cock","Setter","Kees","Leon","Pins","Newf","Pug","Sam"]
def coeff(d):
    v=np.zeros(20)
    for i,x in d.items(): v[i]=x
    return v
designs={
    "related_blend":coeff({18:.40,8:.25,7:.20,12:.15}),
    "averaged_analogies":coeff({18:.40,6:.50,4:-.20,13:.20,12:.40,8:.30,9:-.30,5:-.30}),
    "pug_coat_markings":coeff({18:1.,6:.5,4:-.5,13:.5,12:-.5}),
}
for label,c in designs.items():
    v=c@C
    nr=np.linalg.norm(v)
    cosine=C@v/(np.linalg.norm(C,axis=1)*nr)
    proj=C@F
    fv=v@F
    functional=proj@fv/(np.linalg.norm(proj,axis=1)*np.linalg.norm(fv))
    print(label, "coefficient sum",c.sum(),"norm",nr,"coordinate sum",v.sum(),
          "bias combination",float(c@b))
    print("head cosines",[(names[i],round(float(cosine[i]),3)) for i in np.argsort(-cosine)])
    print("weight-product cosines",[(names[i],round(float(functional[i]),3))
                                   for i in np.argsort(-functional)])
    print("top SVD coordinates",np.round(v@np.load("/work/head_geometry.npz")["Vt"][:10].T,3))
np.savez("/work/semantic_designs.npz",**designs)
