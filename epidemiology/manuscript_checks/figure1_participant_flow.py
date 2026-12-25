"""Draws Figure 1 (participant flow) of the manuscript as a 300-DPI grayscale PNG.

All counts are unweighted and come from the analysis files built by v3/03_build.py
(women_ever_married.csv, pregnancies_last5y.csv and births.csv exported by v3/10_export.py);
see tables_2_3_characteristics_and_sample_flow.py for the script that computes them.
Output: Figure1_participant_flow.png in the current folder.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"]="DejaVu Serif"
fig,ax=plt.subplots(figsize=(7.6,6.24),dpi=300); ax.set_xlim(0,760); ax.set_ylim(624,0); ax.axis("off")
def box(x,y,w,h,lines,fill="white"):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=8",fc=fill,ec="black",lw=0.9))
    for i,(t,b) in enumerate(lines):
        ax.text(x+w/2,y+24+16*i-4,t,ha="center",va="baseline",fontsize=8.3 if b else 7.2,fontweight="bold" if b else "normal")
def arr(pts,head=True):
    xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
    ax.plot(xs,ys,color="black",lw=0.9)
    if head: ax.annotate("",xy=pts[-1],xytext=pts[-2],arrowprops=dict(arrowstyle="-|>",color="black",lw=0.9,mutation_scale=9))
G="#e6e6e6"
box(70,48,620,56,[("Ever-married women, NFHS-4 and NFHS-5",1),("Five South Indian states and one union territory · n = 157,270 · prevalence analysis",0)])
box(216,136,320,56,[("Women married only once",1),("n = 155,412",0)])
box(556,136,190,56,[("Married more than once",0),("1,858 excluded",0)])
box(24,232,332,56,[("Pregnancies (reproductive calendar)",1),("0–59 months before interview · n = 57,659",0)])
box(404,232,342,56,[("Live births (birth history)",1),("n = 310,837",0)])
box(24,320,332,88,[("Spontaneous loss analysis",1),("n = 55,417 pregnancies, 3,401 losses",0),("Excluded: 2,018 induced abortions and",0),("224 terminations of unknown type",0)],G)
box(452,320,294,104,[("Low birth weight analysis",1),("n = 50,352 singleton births, 7,689 LBW",0),("Born 0–59 months before interview",0),("Excluded: 970 multiple births and",0),("1,240 births without a recorded weight",0)],G)
box(452,440,294,72,[("Infant death analysis",1),("n = 98,326 births, 2,418 deaths",0),("Born 12–119 months before interview",0)],G)
box(452,528,294,72,[("Neonatal death analysis",1),("n = 52,262 births, 841 deaths",0),("Born 1–59 months before interview",0)],G)
arr([(380,104),(380,136)]); arr([(536,164),(556,164)])
arr([(376,192),(376,212),(190,212),(190,232)]); arr([(376,212),(575,212),(575,232)])
arr([(190,288),(190,320)]); arr([(428,288),(428,564)],head=False)
for y in (372,476,564): arr([(428,y),(452,y)])
fig.savefig("Figure1_participant_flow.png",dpi=300,bbox_inches="tight",pad_inches=0.05,facecolor="white")
from PIL import Image; im=Image.open("Figure1_participant_flow.png").convert("L"); im.save("Figure1_participant_flow.png",dpi=(300,300)); print(im.size)
