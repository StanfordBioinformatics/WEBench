# WHY: Rank legal group partitions by their alternating-species contrast energy in weight space.
import numpy as np,itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dogs=[0,1,3,7];cats=[2,4,5,6]
v=W["fc2_w"]-W["fc2_w"].mean(axis=0,keepdims=True)
mats={"fc2":v,"head":v@W["fc1_w"]}
for name,z in mats.items():
    G=z@z.T; G/=np.trace(G)/8
    rows=[]
    seen=set()
    for dd in itertools.combinations(dogs,2):
      for cc in itertools.combinations(cats,2):
        a=tuple(sorted(dd+cc));b=tuple(j for j in range(8) if j not in a)
        key=tuple(sorted([a,b]))
        if key in seen:continue
        seen.add(key)
        n1=np.zeros(8);n2=np.zeros(8)
        for j in a:n1[j]=1 if j in dogs else -1
        for j in b:n2[j]=1 if j in dogs else -1
        e1=n1@G@n1;e2=n2@G@n2
        co=n1@G@n2/np.sqrt(e1*e2)
        rows.append((float(e1+e2),key,float(e1),float(e2),float(co)))
    rows.sort()
    print(name,"lowest alternating-contrast energies:")
    for row in rows[:10]:print(row)
    n1=np.array([1,1,-1,0,0,0,-1,0])
    n2=np.array([0,0,0,1,-1,-1,0,1])
    print("A/B contrast cosine:",(n1@G@n2)/np.sqrt((n1@G@n1)*(n2@G@n2)))
    ev,U=np.linalg.eigh(G)
    print("Eigenvalues:",ev)
    print("Two weakest nonconstant directions:\n",U[:,1:3])
