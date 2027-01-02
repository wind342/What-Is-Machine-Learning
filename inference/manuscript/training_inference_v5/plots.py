"""Vector figures, 161 mm wide. Input is the checked measurement export."""
import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE=Path(__file__).resolve().parent
ink,blue,rust,pale,grid='#142F43','#006B83','#A23E16','#EEF1F3','#D2DCE0'
data=json.loads((HERE/'measurements.json').read_text())
arches=['reach2','transformer']

def finish(fig,out,name):
    fig.savefig(out/(name+'.pdf'),metadata={'Creator':'Mian Wang','CreationDate':None})
    plt.close(fig)

def dots(out,context):
    fig, axes=plt.subplots(1,2,figsize=(161/25.4,2.03 if context else 2.32))
    fig.subplots_adjust(left=.199 if context else .252,right=.973,top=.80,bottom=.235 if context else .21,wspace=.17)
    labels=(['Random','Reshuffled','Coherent'] if context else
            ['Direct','Trained blanks','Trained bits','Bits added later','Reassigned later'])
    for col,ax in enumerate(axes):
        title=(['Next site correct','Both correct'] if context else ['Reach2','Transformer'])[col]
        ax.text(-.01,1.12,'ab'[col]+'   '+title,weight='bold',fontsize=9.5,transform=ax.transAxes)
        ax.set_xticks([0,25,50,75,100])
        ax.set_xlim(-3,103)
        ax.set_ylim(len(labels)-.52,-.54)
        ax.set_yticks(range(len(labels)),labels if col==0 else [])
        ax.tick_params(length=0,pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=grid,lw=.6)
        ax.spines[:].set_visible(False)
        ax.set_xlabel('Held accuracy (%)' if not context else ('Walks (%)' if not col else 'Pairs (%)'),labelpad=2)
        if not context:
            ax.axhline(2.5,lw=.75,color='#889BA6',ls='--')
        for j in range(len(labels)):
            for a in (range(2) if context else [col]):
                if context:
                    rec=data['context'][arches[a]]['ABC'[j]]
                    vals=rec['next'] if col==0 else np.array(rec['pairs'])*100/396
                    pos=j+(-.185 if not a else .185)
                else:
                    vals=data['routes'][arches[a]][['direct','blank2','free2','bit_append_2','bit_swap_2'][j]]
                    pos=j
                color=[blue,rust][a]
                for n,x in enumerate(vals):
                    ax.scatter(x,pos+(n-1)*(.09 if context else .18),s=17,facecolors='white',
                               edgecolors=color,linewidths=1.05,marker=['o','s'][a],clip_on=False)
                ax.plot([np.mean(vals)]*2,[pos-(.125 if context else .25),pos+(.125 if context else .25)],
                        color=ink,lw=1.25)
    finish(fig,out,'context' if context else 'routes')

def proof(out):
    fig,axes=plt.subplots(1,2,figsize=(161/25.4,1.47))
    fig.subplots_adjust(left=.116,right=.988,top=.63,bottom=.19,wspace=.36)
    for a,ax in enumerate(axes):
        ax.set_xlim(0,7)
        ax.set_ylim(2,0)
        ax.axis('off')
        ax.text(-.5,-.94,'ab'[a]+'    Transformer '+str(101+a),weight='bold',fontsize=9.5)
        for j,t in enumerate('0123DSB'):
            ax.text(j+.5,-.26,t,ha='center',weight='bold')
        for i,row in enumerate(data['witness'][str(101+a)]):
            ax.text(-.19,i+.5,['115','167'][i],va='center',ha='right')
            for j,x in enumerate(row):
                ax.add_patch(Rectangle((j+.03,i+.03),.94,.94,ec='none',fc=[blue,rust][a] if x else pale))
                ax.text(j+.5,i+.5,'1' if x else '–',weight='bold',ha='center',va='center',color='white' if x else '#718390')
    finish(fig,out,'proof')

def make(out):
    with mpl.rc_context({'font.family':'DejaVu Sans','font.size':8.3,'pdf.fonttype':42,
                         'axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink}):
        dots(out,True)
        dots(out,False)
        span(out)
        roots(out)
        proof(out)


def span(out):
    fig,axes=plt.subplots(1,2,figsize=(161/25.4,2.04))
    fig.subplots_adjust(left=.135,bottom=.18,right=.996,top=.75,wspace=.08)
    for j,(ax,arch) in enumerate(zip(axes,arches)):
        ax.axis('off')
        ax.set_xlim(0,3)
        ax.set_ylim(5,0)
        ax.text(.04,-1.44,['a   Reach2','b   Transformer'][j],weight='bold',fontsize=9.7)
        for col,seed in enumerate([101,102,103]):
            ax.text(col+.5,-.37,str(seed),ha='center',color=ink)
        if j==0:
            ax.text(-.12,-.37,'Span × calls',ha='right',weight='bold',fontsize=8)
        for i,row in enumerate(data['span'][arch]):
            if j==0:
                ax.text(-.12,i+.5,f'{16>>i} × {1<<i}',ha='right',va='center',fontsize=9.2)
            for col,val in enumerate(row):
                color=[blue,rust][j] if val==65536 else (pale if i!=2 else grid)
                ax.add_patch(Rectangle((col+.016,i+.033),.968,.934,lw=0,fc=color))
                ax.text(col+.5,i+.5,f'{val:,}',ha='center',va='center',
                        fontsize=8.4,color='white' if val==65536 else ink,weight='bold' if val==65536 else 'normal')
        ax.text(1.5,5.98,'Exact rings out of 65,536',ha='center',fontsize=8.25)
    finish(fig,out,'span')

def roots(out):
    fig,ax=plt.subplots(figsize=(161/25.4,1.34))
    fig.subplots_adjust(left=.005,right=.995,bottom=.02,top=.98)
    ax.axis('off')
    ax.set_xlim(-8,52)
    ax.set_ylim(4.55,-1.35)
    for col,title in enumerate(['Input','After one call','After two calls']):
        xc=col*18+8
        ax.text(xc,-.48,title,ha='center',va='center',weight='bold',fontsize=8.6)
        for i,row in enumerate(data['roots']):
            y=i*2.15
            if col==0:
                ax.text(-.6,y+.81,['Learned','Half-turn'][i],va='center',ha='right',fontsize=8.2)
            for q,b in enumerate(row[col]):
                x=col*18+q
                ax.add_patch(Rectangle((x+.04,y),.92,1.62,lw=0,fc=([blue,rust][i] if b else pale)))
                ax.text(x+.5,y+.81,str(b),ha='center',va='center',fontsize=7.1,
                        color='white' if b else ink,weight='bold' if b else 'normal')
            if col<2:
                ax.text(xc+9,y+.8,'→',ha='center',va='center',fontsize=10)
    finish(fig,out,'roots')

if __name__=='__main__':
    make(HERE)
