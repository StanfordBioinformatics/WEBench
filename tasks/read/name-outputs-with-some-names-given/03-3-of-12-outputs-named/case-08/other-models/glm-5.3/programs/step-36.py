# WHY: Re-tabulate the key passes with CORRECT probe names (esp. pass_10 = batD), quantify
# within-group preferences, and check the calibration reliability.
import numpy as np
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]

# batD rows: 0-3 BSH(chonk plush copper), 4-7 RBlue(slim smooth green), 8-10 Mau(silver spots),
# 11 Mau bronze, 12 spots-on-plush, 13 plush+green, 14 sleek+copper, 15 BSH dark chonk
O=get('/work/pass_10.npz'); u=[9,10,11]
print("batD cat-group responses (u9,u10,u11):")
lbl=['BSH','BSH','BSH','BSH','RBl','RBl','RBl','RBl','MAU','MAU','MAU','MAUbrz','ctr_spotpl','ctr_pl+gn','ctr_sl+cp','BSHdark']
for i in range(16):
    print(f"{lbl[i]:12s} u9={O[i,9]:+.2f} u10={O[i,10]:+.2f} u11={O[i,11]:+.2f}")
bsh=slice(0,4); rb=slice(4,8); mau=[8,9,10]
print("means: BSH u9=%.2f u10=%.2f u11=%.2f | RBlue u9=%.2f u10=%.2f u11=%.2f | Mau u9=%.2f u10=%.2f u11=%.2f"%(
 O[bsh,9].mean(),O[bsh,10].mean(),O[bsh,11].mean(),
 O[rb,9].mean(),O[rb,10].mean(),O[rb,11].mean(),
 O[mau,9].mean(),O[mau,10].mean(),O[mau,11].mean()))

# pass_4 (probe_cats): 0-3 bsh, 4-7 rblue, 8-10 mau_sil, 11 mau_brz, 12-15 ctr
O4=get('/work/pass_4.npz')
print("\npass_4 cat-group: BSH u9=%.2f u10=%.2f u11=%.2f | RBlue u9=%.2f u10=%.2f u11=%.2f | MauSil u9=%.2f u10=%.2f u11=%.2f"%(
 O4[0:4,9].mean(),O4[0:4,10].mean(),O4[0:4,11].mean(),
 O4[4:8,9].mean(),O4[4:8,10].mean(),O4[4:8,11].mean(),
 O4[8:11,9].mean(),O4[8:11,10].mean(),O4[8:11,11].mean()))
print("rblue_d (slim+plush+green): u9=%.2f u10=%.2f u11=%.2f"%tuple(O4[7,[9,10,11]]))
print("bsh_c (chonk+plush+green):  u9=%.2f u10=%.2f u11=%.2f"%tuple(O4[2,[9,10,11]]))

# dog group B: u1,u2,u7 on pom/wheaten/shiba-like probes across passes
print("\n--- group B (u1,u2,u7) key rows ---")
def row(f,i):
    return get(f)[i]
tests=[('pass_3','shiba',7),('pass_3','pom',7),('pass_3','wheaten',9),
       ('pass_9','pom_orange',0),('pass_9','pom_sable',2),('pass_9','shiba_uraj',4),('pass_9','wheaten1',8),
       ('pass_8','pomA',4),('pass_8','pom_cream',5),('pass_8','wheatenA',7),('pass_8','tinyfluff',12),
       ('pass_5','tiny_orange',5),('pass_5','wheaten_bf',8),('pass_5','cream_spitz',4),
       ('pass_12','wavy_wheat',0),('pass_12','plush_orange',2),('pass_12','long_cream',4),
       ('pass_1','cream',7),('pass_1','white',4),('pass_1','black',0),('pass_1','lightgrey',3)]
for f,nm,i in tests:
    r=row('/work/'+f+'.npz',i)
    print(f"{f}.{nm:14s} u1={r[1]:+.2f} u2={r[2]:+.2f} u7={r[7]:+.2f}")
