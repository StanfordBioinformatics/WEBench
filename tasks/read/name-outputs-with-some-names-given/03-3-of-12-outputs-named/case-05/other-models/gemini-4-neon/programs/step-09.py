# WHY: Format and analyze all 64 stimulus logit responses from passes 1..4 to map unit selectivities against the 3 anchor units and plan targeted disambiguation experiments.
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]
p2 = np.load("/work/pass_2.npz")["source__outputs"]
p3 = np.load("/work/pass_3.npz")["source__outputs"]
p4 = np.load("/work/pass_4.npz")["source__outputs"]

labels1 = [
    "P1.00 Black(10)", "P1.01 Charcoal(38,32,28)", "P1.02 CoolGrey(128)", "P1.03 SilverWhite(215)",
    "P1.04 PureWhite(248)", "P1.05 WarmWheat(232,212,175)", "P1.06 PaleFawn(200,175,135)", "P1.07 GoldTan(215,155,85)",
    "P1.08 FoxOrange(210,115,45)", "P1.09 RuddyCinn(155,75,35)", "P1.10 ChocBrown(85,50,30)", "P1.11 WoodTan(160,125,85)",
    "P1.12 GreenGrass(70,145,50)", "P1.13 DarkOlive(45,85,35)", "P1.14 SkySnowBlue(140,185,235)", "P1.15 MidGrey(128)"
]
labels2 = [
    "P2.00 Grass+White", "P2.01 Grass+Wheat", "P2.02 Grass+Fawn", "P2.03 Grass+Orange",
    "P2.04 Grass+Ruddy", "P2.05 Grass+GreyBrn", "P2.06 Grass+Black", "P2.07 Grass+Spotted",
    "P2.08 Indr+White", "P2.09 Indr+Wheat", "P2.10 Indr+Fawn", "P2.11 Indr+Orange",
    "P2.12 Indr+Ruddy", "P2.13 Indr+GreyBrn", "P2.14 Indr+Black", "P2.15 Indr+Spotted"
]
labels3 = [
    "P3.00 TickedRuddy(Aby)", "P3.01 LeopardSpots(Ben)", "P3.02 MarbledSwirl(Ben)", "P3.03 HTabbyGrey(MC)",
    "P3.04 Tabby+WhtChest(MC)", "P3.05 FluffyWhite(Sam/GP)", "P3.06 ShaggyWheat(WhT)", "P3.07 FlufOrangeBall(Pom)",
    "P3.08 OrgTop+WhtBot(Shib)", "P3.09 Fawn+BlkMask(Pug)", "P3.10 Blk+RustPts(MPin)", "P3.11 ShaggyBlack(Newf)",
    "P3.12 WiryBlack(Scot)", "P3.13 BlackWhitePatch", "P3.14 HighFreqGreyNoise", "P3.15 LowFreqGreyCloud"
]
labels4 = [
    "P4.00 Port:Abyssinian", "P4.01 Port:Bengal", "P4.02 Port:MaineCoon", "P4.03 Port:Pomeranian*",
    "P4.04 Port:ShibaInu", "P4.05 Port:WheatenTerr*", "P4.06 Port:GreatPyr", "P4.07 Port:Samoyed",
    "P4.08 Port:Pug", "P4.09 Port:MinPin(B&T)", "P4.10 Port:MinPin(Red)", "P4.11 Port:Newfoundland",
    "P4.12 Port:ScotTerr*", "P4.13 Ctl:Wht+PointEar", "P4.14 Ctl:Wht+FlopEar", "P4.15 Ctl:Blk+PointEar"
]

anchor = {7: "Pom", 8: "WhT", 11: "Sco"}
hdr = "Stimulus                  " + "".join(f"  u{u:2d}{'*' if u in anchor else ' '}" for u in range(12)) + " | Top 3"

def show_table(title, arr, labels):
    print(f"\n=== {title} ===")
    print(hdr)
    for i, lab in enumerate(labels):
        row = arr[i]
        top3 = np.argsort(-row)[:3]
        tstr = " ".join(f"u{u}({row[u]:+.1f})" for u in top3)
        print(f"{lab:26s}" + "".join(f"{v:+6.1f}" for v in row) + f" | {tstr}")

show_table("PASS 1: UNIFORM COLORS", p1, labels1)
show_table("PASS 2: COATS ON GRASS vs INDOOR", p2, labels2)
show_table("PASS 3: TEXTURES & MOTIFS", p3, labels3)
show_table("PASS 4: SCHEMATIC PORTRAITS", p4, labels4)

# Also show top-8 stimuli per unit across all 64 stimuli (raw logits and mean-centered across units per stimulus)
all_out = np.vstack([p1, p2, p3, p4])
all_lab = labels1 + labels2 + labels3 + labels4
all_rel = all_out - all_out.mean(axis=1, keepdims=True)

print("\n=== TOP 8 STIMULI PER UNIT (by logit relative to stimulus mean) ===")
for u in range(12):
    tag = f" [{anchor[u]}]" if u in anchor else ""
    order = np.argsort(-all_rel[:, u])[:8]
    items = [f"{all_lab[i]}({all_out[i,u]:+.1f}, rel={all_rel[i,u]:+.1f})" for i in order]
    print(f"u{u:2d}{tag:6s}:")
    for it in items:
        print(f"    {it}")
