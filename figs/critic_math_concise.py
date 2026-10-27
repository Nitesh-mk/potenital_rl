import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
NAVY="#14213D"; BLUE="#2a78d6"; ORG="#eb6834"; PUR="#7c4dbd"; GRAY="#6A7179"; BG="#F7F6F2"
plt.rcParams["mathtext.fontset"]="dejavusans"
fig,ax=plt.subplots(figsize=(17,7)); ax.set_xlim(0,200); ax.set_ylim(0,80); ax.axis("off")
def B(cx,cy,w,h,col,top,bot,fc="#FDFDFB"):
    ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle="round,pad=0.3,rounding_size=1.8",fc=fc,ec=col,lw=2.4))
    ax.text(cx,cy+h/2-3,top,ha="center",va="top",fontsize=13,weight="bold",color=col)
    ax.text(cx,cy-h/2+3.2,bot,ha="center",va="bottom",fontsize=14.5,color=NAVY,linespacing=1.6)
def A(x1,y1,x2,y2,c=GRAY):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=2.2,shrinkA=0,shrinkB=0))
ax.text(100,78,"Critic: from what it sees to one score V",ha="center",va="top",fontsize=18,weight="bold",color=NAVY)
B(16,58,26,16,BLUE,"me","$x_{me}$  (19)")
B(16,24,26,16,ORG,"other robots","$x_j$  (13, from me)")
B(55,58,30,16,BLUE,"summarise",r"$h_{me}=f(x_{me})$")
B(55,24,30,16,ORG,"summarise (same g)",r"$h_j=g(x_j)$")
B(106,44,46,22,PUR,"who matters?",r"$w_j=\mathrm{softmax}(q\cdot k_j/8)$"+"\n"+r"$f=\sum_j w_j v_j$")
B(106,13,46,15,PUR,"everyone",r"$m=\mathrm{mean}(h_j)$")
B(152,44,24,16,NAVY,"combine",r"$z=[h_{me},f,m]$",fc="#EEF2F8")
B(186,44,26,16,NAVY,"score",r"$V=u\cdot\tanh(Ez)$",fc="#EEF2F8")
A(29.5,58,39.5,58,BLUE); A(29.5,24,39.5,24,ORG)
A(70.5,58,82.5,51,BLUE); A(70.5,26,82.5,38,ORG); A(70.5,20,82.5,14,ORG)
ax.text(76,58,"q",fontsize=12,color=BLUE,va="bottom"); ax.text(77.5,30,"k, v",fontsize=12,color=ORG,ha="left")
A(129.5,44,139.5,44,PUR); A(129.5,13,145,35.5,PUR)
ax.plot([55,55,152],[66.5,71,71],color=BLUE,lw=2,ls="--"); A(152,71,152,52.5,BLUE)
A(164.5,44,172.5,44,NAVY)
ax.text(100,2,"Same critic for every robot (each takes a turn as “me”).  Any number of robots, any order.  Training only.",
        ha="center",va="bottom",fontsize=12,color=GRAY)
fig.savefig("figs/critic_math_concise.png",dpi=150,bbox_inches="tight",facecolor=BG)
