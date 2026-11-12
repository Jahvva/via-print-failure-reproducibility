"""Editable schematic; illustrative geometry only, no experimental data or graph code.

Contract: native rectangles -> 12 node attributes -> separate G3 connectivity.
Python/matplotlib, 140 mm manuscript width; vector PDF/SVG, 600 dpi PNG.
The compass denotes node attributes, never edge relations. Graph is schematic.
"""
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Arc

OUT = Path(__file__).resolve().parent
NAVY, BLUE, ORANGE = '#20364B', '#D9EAF5', '#E8A15B'
plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial'],
    'font.size':7, 'text.color':NAVY, 'mathtext.fontset':'dejavusans',
    'pdf.fonttype':42, 'svg.fonttype':'none', 'lines.linewidth':.8})
fig = plt.figure(figsize=(140/25.4, 85/25.4), facecolor='white')
ax = fig.add_axes([0,0,1,1]); ax.set(xlim=(0,140),ylim=(0,85)); ax.axis('off')
def text(x,y,s,**kw):
    return ax.text(x,y,s,ha=kw.pop('ha','center'),va='center',**kw)
def line(x1,y1,x2,y2,**kw):
    ax.plot([x1,x2],[y1,y2],color=NAVY,lw=.8,**kw)
text(70,81,'Geometry-aware graph representation of native via target layouts.',fontsize=8.5,fontweight='bold')
for x,label in [(2,'(a) Native target layout'),(44,'(b) Geometric encoding'),(100,'(c) G3 layout graph')]:
    text(x,73,label,ha='left',fontsize=7.5,fontweight='bold')
# Five native footprints. Their positions are echoed by graph nodes.
centers=[(20,49),(8,49),(32,49),(20,62),(20,36)]
sizes=[(6,5),(4,7),(5,4),(8,3),(4,7)]
ax.add_patch(Rectangle((2,29),36,40,fill=False,ec=NAVY,lw=.8))
for i,((x,y),(w,h)) in enumerate(zip(centers,sizes)):
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=ORANGE if i==0 else BLUE,ec=NAVY,lw=.8))
text(20,49,r'$r_i$',fontsize=8)
text(20,24,'Native target rectangles',fontsize=7)
text(20,19,'One rectangle = one node',fontsize=7)
# Compass is a feature explanation, not a graph or an angular partition.
cx,cy=70,49
for dx,dy,label in [(-1,0,'Left'),(1,0,'Right'),(0,1,'Up'),(0,-1,'Down'),
                    (-1,1,'Up-left'),(1,1,'Up-right'),(-1,-1,'Down-left'),(1,-1,'Down-right')]:
    norm=math.hypot(dx,dy);ux,uy=dx/norm,dy/norm
    ax.annotate('',xy=(cx+ux*11,cy+uy*11),xytext=(cx+ux*4,cy+uy*4),
        arrowprops={'arrowstyle':'->','color':NAVY,'lw':.7,'linestyle':':'})
    text(cx+ux*17,cy+uy*17,label,fontsize=6.5)
ax.add_patch(Rectangle((cx-3,cy-2.5),6,5,fc=ORANGE,ec=NAVY,lw=.8))
text(cx,cy,r'$r_i$',fontsize=8)
text(70,26,'4 geometric + 8 proximity attributes',fontsize=7)
text(70,19,r'$\mathbf{x}_i=[c_i^x/L,\ c_i^y/L,\ w_i/L,\ h_i/L,$',fontsize=7.3)
text(70,13,r'$q_i^{(1)},\ldots,q_i^{(8)}]\ \in\mathbb{R}^{12}$',fontsize=7.3)
text(70,6,'Directions describe node attributes',fontsize=6.8)
# Undirected strokes encode symmetrized connections stored in both directions.
pts=[(x+100,y) for x,y in centers]
for j in range(1,5):line(*pts[0],*pts[j])
for i,(x,y) in enumerate(pts):
    ax.add_patch(Circle((x+1.7,y+1.7),1.8,fill=False,ec=NAVY,lw=.7,zorder=2.5))
    ax.add_patch(Circle((x,y),2.5,fc=ORANGE if i==0 else BLUE,ec=NAVY,lw=.8,zorder=3))
text(120,49,r'$r_i$',fontsize=8)
text(120,29,'Nodes: native target rectangles',fontsize=6.5)
text(120,23,'G3 geometric-neighbor connections',fontsize=6.3)
text(120,18,'Relation 1; stored both ways',fontsize=6.5)
text(120,12,'Self-loops: relation 0',fontsize=6.5)
text(120,6,'Schematic topology',fontsize=6.5,fontstyle='italic')
for ext in ['pdf','svg','png']:
    fig.savefig(OUT/f'geometry_to_graph.{ext}',dpi=600,facecolor='white')
plt.close(fig)
