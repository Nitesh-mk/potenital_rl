import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
NAVY="#14213D"; BLUE="#2a78d6"; ORG="#eb6834"; GRAY="#5b6573"; LG="#C9D1DC"; PUR="#7c4dbd"; BG="#F7F6F2"; TXT="#2e3846"
fig,ax=plt.subplots(figsize=(21,12)); ax.set_xlim(0,210); ax.set_ylim(0,123); ax.axis("off")
plt.rcParams["mathtext.fontset"]="dejavusans"
def box(x,y,w,h,col,fc="#FDFDFB",lw=2.2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.3,rounding_size=1.6",fc=fc,ec=col,lw=lw))
def T(x,y,s,fs=11.5,c=TXT,**k): ax.text(x,y,s,fontsize=fs,color=c,va="top",**k)
def head(x,y,s,c): ax.text(x,y,s,fontsize=13.5,weight="bold",color=c,va="top")
def arrow(x1,y1,x2,y2,c=GRAY,lw=2,rad=0):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,shrinkA=0,shrinkB=0,connectionstyle=f"arc3,rad={rad}"))
ax.text(105,121.6,"How the critic turns what it sees into one score  V  (for one robot, “me”)",ha="center",fontsize=18,weight="bold",color=NAVY,va="top")
ax.text(105,116.2,"Read left to right.  Letters A, B, C, … are tables of numbers the critic learns during training.  tanh(·) squashes any value into the range −1 … +1.",ha="center",fontsize=11.5,color=GRAY,va="top")
for x,lab in [(2,"①  WHAT IT SEES"),(52,"②  SUMMARISE"),(102,"③  DECIDE WHO MATTERS"),(158,"④  SCORE")]:
    ax.text(x,111.2,lab,fontsize=12.5,weight="bold",color=GRAY,va="top")

# column 1 ---------------------------------------------------------------
box(2,66,44,37,BLUE); head(4,101.5,"My numbers   $x_{me}$   (19 numbers)",BLUE)
T(4,95.5,"• how lost I am:  log of my uncertainty\n• how far my goal is, and its direction\n• neighbours nearby, am I in a swarm,\n   how big is it, is it heading my way\n• landmarks along my planned route\n• (training only) my true position error,\n   true distance to goal, time so far",11)
for dx,dy in [(1.6,-1.6),(0.8,-0.8)]:
    ax.add_patch(FancyBboxPatch((2+dx,9+dy),44,52,boxstyle="round,pad=0.3,rounding_size=1.6",fc="#FDFDFB",ec=ORG,lw=1.2,alpha=0.6))
box(2,9,44,52,ORG); head(4,59.5,"Robot j’s numbers   $x_j$   (13)",ORG)
T(4,53.5,"measured from MY position, with my goal\nstraight ahead (+x):\n• where robot j is:  ahead/behind, left/right,\n   and how far\n• which way j is heading\n• which way j’s goal is, and how far\n• how lost j is\n• same swarm as me?  in any swarm?\n• has j already arrived?",11)
T(4,15.5,"one block like this for every other robot:\n$j = 1, 2, \\ldots, N-1$  (any N, any order)",10.5,ORG)

# column 2 ---------------------------------------------------------------
box(52,72,46,26,BLUE); head(54,96.5,"Summarise me",BLUE)
T(54,90.5,r"$h_{me} = \tanh(\,B\,\tanh(A\,x_{me} + a) + b\,)$",13,NAVY)
T(54,82.5,"19 numbers → 64 numbers that describe\nmy situation",11)
box(52,26,46,34,ORG); head(54,58.5,"Summarise each robot j",ORG)
T(54,52.5,r"$h_j = \tanh(\,D\,\tanh(C\,x_j + c) + d\,)$",13,NAVY)
T(54,44.5,"13 numbers → 64 numbers per robot\n\nthe SAME C, D for every robot, so the\ncritic reads every robot the same way",11)
arrow(46.6,84,51.4,84,BLUE); arrow(46.6,40,51.4,40,ORG)

# column 3 ---------------------------------------------------------------
box(102,45,52,58,PUR); head(104,101.5,"Focus: who matters most to me?",PUR)
T(104,95,"1. my question     "+r"$q = W_q\,h_{me}$",12,NAVY)
T(104,88.5,"2. robot j’s tag   "+r"$k_j = W_k\,h_j$",12,NAVY)
T(104,82,"3. match score    "+r"$s_j = \dfrac{q \cdot k_j}{8}$",12,NAVY)
T(104,73,"4. weights          "+r"$w_j = \dfrac{e^{\,s_j}}{\sum_i e^{\,s_i}}$",12,NAVY)
T(104,63.5,"     (all ≥ 0, add up to 1; arrived robots get 0)",10.5,GRAY)
T(104,58.5,"5. focus summary  "+r"$f = \sum_j w_j\,(W_v\,h_j)$",12,NAVY)
T(104,51.5,"e.g. 3 robots, s = 2.0, 0.5, −1.0  →  w = 0.79, 0.18, 0.04",10.5,PUR)
box(102,9,52,30,PUR); head(104,37.5,"Average: the overall picture",PUR)
T(104,31,r"$m = \dfrac{1}{K}\sum_{j} h_j$",13,NAVY)
T(104,21.5,"plain average over the K robots still\ntravelling (arrived robots left out)",11)
arrow(98.6,85,101.4,92,BLUE); arrow(98.6,47,101.4,80,ORG,rad=0.0); arrow(98.6,36,101.4,26,ORG)

# column 4 ---------------------------------------------------------------
box(158,77,50,26,NAVY,fc="#EEF2F8"); head(160,101.5,"Put the three summaries side by side",NAVY)
T(160,94,r"$z = [\;h_{me}\;|\;f\;|\;m\;]$",14,NAVY)
T(160,86,"64 + 64 + 64 = 192 numbers:\nme, who matters, everyone",11)
box(158,47,50,25,NAVY,fc="#EEF2F8"); head(160,70.5,"One final score",NAVY)
T(160,63.5,r"$V = u \cdot \tanh(E\,z + e) + u_0$",14,NAVY)
T(160,55.5,"V = how good my situation is, i.e. how\nmuch reward I expect from now to my goal",11)
box(158,9,50,33,GRAY); head(160,40.5,"How V is used in training",GRAY)
T(160,34,"surprise = what happened − what V expected", 10.8, NAVY)
T(160,28.5,r"$\delta_t = r_t + \gamma\,V_{t+1} - V_t$",13,NAVY)
T(160,21.5,"surprise > 0: that join/solo choice worked out\nbetter than expected → do it more often\nsurprise < 0 → do it less often",10.8)
ax.plot([75,75,183],[98.6,104.6,104.6],color=BLUE,lw=1.8,ls="--"); arrow(183,104.6,183,103.6,BLUE)
ax.text(129,105.3,"my summary $h_{me}$ also goes straight to the score",fontsize=10,color=BLUE,ha="center",va="bottom")
arrow(154.6,85,157.4,85,PUR)
ax.plot([154.6,156,156],[24,24,80],color=PUR,lw=2); arrow(156,80,157.4,80,PUR)
arrow(183,76.4,183,72.6,NAVY); arrow(183,46.4,183,42.6,NAVY)

# footer ---------------------------------------------------------------
box(2,0.5,206,5.5,LG,fc="#ECEFF4",lw=1)
ax.text(105,3.25,"All learned numbers (A, a, B, b, C, c, D, d, W q, W k, W v, E, e, u, u0): 47,809 in total.   The same critic is run once for every robot, each taking a turn as “me”.   Used only in training.",
        ha="center",va="center",fontsize=11,color=NAVY)
fig.savefig("/root/work/potential_game_RL/figs/critic_math_flow.png",dpi=150,bbox_inches="tight",facecolor=BG)
