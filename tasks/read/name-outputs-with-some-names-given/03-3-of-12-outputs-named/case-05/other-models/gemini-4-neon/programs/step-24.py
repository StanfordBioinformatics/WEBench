# WHY: Compare u0, u6, and u9 across all 192 probes from passes 1..12 and inspect which identified dog units share the fc1 neurons that most strongly separate u0, u6, and u9 in fc2_w.
import numpy as np

# Load all 12 passes
outs = np.vstack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1, 13)])

labels = [
    # P1
    "P1.00 Black", "P1.01 Charcoal", "P1.02 CoolGrey", "P1.03 SilverWhite",
    "P1.04 PureWhite", "P1.05 WarmWheat", "P1.06 PaleFawn", "P1.07 GoldTan",
    "P1.08 FoxOrange", "P1.09 RuddyCinn", "P1.10 ChocBrown", "P1.11 WoodTan",
    "P1.12 GreenGrass", "P1.13 DarkOlive", "P1.14 SkySnowBlue", "P1.15 MidGrey",
    # P2
    "P2.00 Grass+White", "P2.01 Grass+Wheat", "P2.02 Grass+Fawn", "P2.03 Grass+Orange",
    "P2.04 Grass+Ruddy", "P2.05 Grass+GreyBrn", "P2.06 Grass+Black", "P2.07 Grass+Spotted",
    "P2.08 Indr+White", "P2.09 Indr+Wheat", "P2.10 Indr+Fawn", "P2.11 Indr+Orange",
    "P2.12 Indr+Ruddy", "P2.13 Indr+GreyBrn", "P2.14 Indr+Black", "P2.15 Indr+Spotted",
    # P3
    "P3.00 TickedRuddy(Aby)", "P3.01 LeopardSpots(Ben)", "P3.02 MarbledSwirl(Ben)", "P3.03 HTabbyGrey(MC)",
    "P3.04 Tabby+WhtChest(MC)", "P3.05 FluffyWhite", "P3.06 ShaggyWheat", "P3.07 FlufOrangeBall",
    "P3.08 OrgTop+WhtBot", "P3.09 Fawn+BlkMask", "P3.10 Blk+RustPts", "P3.11 ShaggyBlack",
    "P3.12 WiryBlack", "P3.13 BlackWhitePatch", "P3.14 HighFreqGreyNoise", "P3.15 LowFreqGreyCloud",
    # P4
    "P4.00 Port:Abyssinian", "P4.01 Port:Bengal", "P4.02 Port:MaineCoon", "P4.03 Port:Pomeranian*",
    "P4.04 Port:ShibaInu", "P4.05 Port:WheatenTerr*", "P4.06 Port:GreatPyr", "P4.07 Port:Samoyed",
    "P4.08 Port:Pug", "P4.09 Port:MinPin(B&T)", "P4.10 Port:MinPin(Red)", "P4.11 Port:Newfoundland",
    "P4.12 Port:ScotTerr*", "P4.13 Ctl:Wht+PointEar", "P4.14 Ctl:Wht+FlopEar", "P4.15 Ctl:Blk+PointEar",
    # P5
    "P5.00 Samoyed(snow,pnt)", "P5.01 Samoyed(grass,pnt)", "P5.02 GreatPyr(grass,flp)", "P5.03 GP_Badger(grass)",
    "P5.04 FullBody:Samoyed", "P5.05 FullBody:GreatPyr", "P5.06 GP_Badger(snow)", "P5.07 Samoyed+FLOPPY",
    "P5.08 PugAbl:FawnOnly", "P5.09 PugAbl:+BlkMask", "P5.10 PugFull(grass)", "P5.11 PugSilver(indr)",
    "P5.12 FullBody:Pug", "P5.13 FullBody:Wheaten*", "P5.14 Port:Wheaten(indr)*", "P5.15 BlackPug(indr)",
    # P6
    "P6.00 Port:Newf(grass)", "P6.01 FullBody:Newf(gr)", "P6.02 Port:Newf(water)", "P6.03 LandseerNewf(gr)",
    "P6.04 FullBody:ScotT*(gr)", "P6.05 Silh:ScotT*(light)", "P6.06 FB:MinPinBT(indr)", "P6.07 FB:MinPinBT(grass)",
    "P6.08 Port:MinPinBT(indr)", "P6.09 Port:MinPinBT(gr)", "P6.10 FB:MinPinRed(indr)", "P6.11 FB:MinPinRed(gr)",
    "P6.12 Port:MinPinChocTan", "P6.13 Split:BlkTop+TanBt", "P6.14 GlossyMahogRed", "P6.15 HeavyShaggyBlack",
    # P7
    "P7.00 Port:AbyRuddy(ind)", "P7.01 Port:AbySorrel(in)", "P7.02 FB:Abyssinian(ind)", "P7.03 Port:Aby(grass)",
    "P7.04 Port:Bengal(indr)", "P7.05 FB:Bengal(indr)", "P7.06 FB:Bengal(grass)", "P7.07 FB:SilverBengal",
    "P7.08 Port:MC_BrnTabby", "P7.09 Port:MC_SilvTabby", "P7.10 Port:MC_OrgTabby", "P7.11 FB:MaineCoon",
    "P7.12 FineTickedRuddy", "P7.13 RosettesOnSilver", "P7.14 ShaggyGreyBrnFur", "P7.15 NeutralGreyCatFace",
    # P8
    "P8.00 Port:ShibaRed(ind)", "P8.01 FB:ShibaRed(grass)", "P8.02 Port:ShibaCream", "P8.03 Port:ShibaBlkTan",
    "P8.04 Port:Pom*(indoor)", "P8.05 FB:Pom*(grass)", "P8.06 Port:PomCream*", "P8.07 OrgTop+WhtBot(gr)",
    "P8.08 SolidOrgOval(gr)", "P8.09 GreyFreq sig=0.3", "P8.10 GreyFreq sig=1.0", "P8.11 GreyFreq sig=2.5",
    "P8.12 GreyFreq sig=6.0", "P8.13 GoldSpots r=1.4", "P8.14 GoldSpots r=3.2", "P8.15 GoldSpots r=8.5",
    # P9
    "P9.00 FineNoise:SilvGrey", "P9.01 FineNoise:BrnGrey", "P9.02 FineNoise:Ruddy", "P9.03 FineNoise:Charcoal",
    "P9.04 Orient:HorizStrk", "P9.05 Orient:VertStrk", "P9.06 Orient:Diag45", "P9.07 Orient:IsoMed0.8",
    "P9.08 GoldSpots r=1.0", "P9.09 GoldSpots r=2.0", "P9.10 GoldSpots r=3.0", "P9.11 GoldSpots r=5.0",
    "P9.12 SilvSpots r=2.0", "P9.13 SilvSpots r=3.5", "P9.14 Mackerel:GoldTan", "P9.15 Mackerel:SilvGrey",
    # P10
    "P10.00 FB:MinPinBT(ind)", "P10.01 FB:MinPinBT(neut)", "P10.02 Sit:MinPinBT(nt)", "P10.03 MinPinBT_NoBrows",
    "P10.04 MinPinBT_+Brows", "P10.05 Sit:MinPinRed(nt)", "P10.06 FB:MinPinRed(nt)", "P10.07 Port:MinPinRed",
    "P10.08 2x2:Smooth+Dog", "P10.09 2x2:Ticked+Cat", "P10.10 2x2:Smooth+Cat", "P10.11 2x2:Ticked+Dog",
    "P10.12 BengalSpot(neut)", "P10.13 BengalMarb(neut)", "P10.14 Crop:MinPinBT", "P10.15 Crop:BengalRoset",
    # P11
    "P11.00 MC:BrnTabby", "P11.01 MC:SilvTabby", "P11.02 MC:BlackSmoke", "P11.03 MC:BicolorTabby",
    "P11.04 MC:TortieCalico", "P11.05 MC:GingerTabby", "P11.06 CloseCat:Grey", "P11.07 CloseCat:Aby",
    "P11.08 CloseCat:Bengal", "P11.09 CloseCat:MC_Brn", "P11.10 Abl:CatEyesWhsk", "P11.11 Abl:DogEyesNose",
    "P11.12 Blknt:Abyssinian", "P11.13 Blknt:Bengal", "P11.14 Blknt:MaineCoon", "P11.15 Blknt:MinPinBT",
    # P12
    "P12.00 Sam(snow_sky,sm)", "P12.01 GP(gr_fnc,badgr)", "P12.02 Sam(snow_sky,pt)", "P12.03 GP(gr_fnc,flp)",
    "P12.04 Newf(gr,flp,blz)", "P12.05 ScotT*(gr,beard)", "P12.06 Newf(water,FB)", "P12.07 ScotT*(gr,FB)",
    "P12.08 Shiba(neut,uraj)", "P12.09 Pom*(neut,fluf)", "P12.10 Shiba_FB(neut)", "P12.11 Pom*_FB(neut)",
    "P12.12 Pug:Fawn(indr)", "P12.13 Pug:Apric(grass)", "P12.14 WhT*:Port(gr)", "P12.15 WhT*:FB(gr)"
]

# 1. Top 12 stimuli where each of u0, u6, u9 beats the OTHER TWO by the largest margin!
cats = [0, 6, 9]
for u in cats:
    others = [v for v in cats if v != u]
    margin = outs[:, u] - np.maximum(outs[:, others[0]], outs[:, others[1]])
    # Also filter to stimuli where u > 0 (or show all)
    order = np.argsort(-margin)[:14]
    print(f"\n=== Top 14 stimuli maximizing u{u} - max(u{others[0]}, u{others[1]}) ===")
    for i in order:
        print(f"  {labels[i]:26s}: u0={outs[i,0]:+5.1f}  u6={outs[i,6]:+5.1f}  u9={outs[i,9]:+5.1f}  | margin={margin[i]:+5.2f}  (u10={outs[i,10]:+5.1f}, u1={outs[i,1]:+5.1f}, u7={outs[i,7]:+5.1f})")

# 2. Pairwise diffs between (u0, u6), (u0, u9), (u6, u9) restricted to stimuli where at least one of {u0,u6,u9} > 1.5
cat_active = np.max(outs[:, cats], axis=1) > 1.5
print(f"\n({cat_active.sum()} stimuli have max(u0,u6,u9) > 1.5)")
for a, b in [(0, 6), (6, 0), (0, 9), (9, 0), (6, 9), (9, 6)]:
    diff = outs[:, a] - outs[:, b]
    idx = np.where(cat_active)[0]
    idx = idx[np.argsort(-diff[idx])[:8]]
    print(f"\n  Active stimuli with largest u{a} - u{b}:")
    for i in idx:
        print(f"    {labels[i]:26s}: u0={outs[i,0]:+5.1f} u6={outs[i,6]:+5.1f} u9={outs[i,9]:+5.1f} | diff={diff[i]:+5.2f}")

# 3. Inspect fc1 neurons that most strongly separate u0, u6, u9 — and see ALL 12 units' weights on those neurons!
fc2_w = W["fc2_w"].astype(np.float64)
roles = {0:"CAT0", 1:"Shib", 2:"GP", 3:"Sam", 4:"Newf", 5:"Pug", 6:"CAT6", 7:"Pom*", 8:"WhT*", 9:"CAT9", 10:"MinP", 11:"Sco*"}
print("\n=== Top fc1 neurons separating each pair in {u0, u6, u9}, showing ALL 12 units ===")
for a, b in [(0, 6), (6, 0), (0, 9), (9, 0), (6, 9), (9, 6)]:
    diff = fc2_w[a] - fc2_w[b]
    top_k = np.argsort(-diff)[:5]
    print(f"\n  Neurons favoring u{a} over u{b}:")
    for k in top_k:
        col = fc2_w[:, k]
        pos = " ".join(f"{roles[u]}({col[u]:+.2f})" for u in np.argsort(-col)[:5])
        neg = " ".join(f"{roles[u]}({col[u]:+.2f})" for u in np.argsort(col)[:4])
        print(f"    h{k:3d} (u{a}={col[a]:+.2f}, u{b}={col[b]:+.2f}): +[{pos}]  -[{neg}]")

# 4. Also check: correlation of (fc2_w[a] - fc2_w[b]) with every dog unit's weight vector!
print("\n=== Cosine of pairwise cat-difference vectors (fc2_w[a]-fc2_w[b]) with all 9 dog units ===")
dogs = [1, 2, 3, 4, 5, 7, 8, 10, 11]
print("  diff    | " + " ".join(f"{roles[d]:6s}" for d in dogs))
for a, b in [(0, 6), (0, 9), (6, 9)]:
    dv = fc2_w[a] - fc2_w[b]
    dv = dv / np.linalg.norm(dv)
    vals = [dv @ (fc2_w[d] / np.linalg.norm(fc2_w[d])) for d in dogs]
    print(f"  u{a}-u{b}   | " + " ".join(f"{v:+6.2f}" for v in vals))

M1 = fc2_w @ W["fc1_w"].astype(np.float64)
print("\n=== Same in M1 = fc2_w @ fc1_w ===")
print("  diff    | " + " ".join(f"{roles[d]:6s}" for d in dogs))
for a, b in [(0, 6), (0, 9), (6, 9)]:
    dv = M1[a] - M1[b]
    dv = dv / np.linalg.norm(dv)
    vals = [dv @ (M1[d] / np.linalg.norm(M1[d])) for d in dogs]
    print(f"  u{a}-u{b}   | " + " ".join(f"{v:+6.2f}" for v in vals))
