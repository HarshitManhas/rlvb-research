"""Build the study figures, PDF report and browser presentation from the two runs."""
import base64
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.backends.backend_pdf import PdfPages
import textwrap

ROOT = Path(__file__).resolve().parent.parent
gpu = ROOT / 'gpu_results'
out = gpu / 'figures'
out.mkdir(exist_ok=True)
ink,muted,teal,plum,ochre,grey = '#152f35','#455d64','#00705d','#6545a6','#b56717','#899ba0'
names=['untrained','reinforce','grpo','grpo_line','em','em_line']
labels=['Untrained','REINFORCE','GRPO','GRPO + belief','EM','EM + belief']
colors=[grey,ochre,teal,teal,plum,plum]
plt.rcParams.update({'text.color':ink,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':ink,
    'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})

def load(folder):
    with (folder/'summary.csv').open() as f:
        return {(row['method'],row['metric'],float(row['noise'])):row for row in csv.DictReader(f)
                if row['panel']=='held_out' and not row['minus']}

G,C=load(gpu),load(ROOT/'study_results')
def val(method,metric,noise=0.,data=G,field='mean'):
    return float(data[method,metric,noise][field])

with (gpu/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['method','noise','metric','cpu_mean','t4_mean','t4_minus_cpu'])
    for k,row in G.items():
        a,b=float(C[k]['mean']),float(row['mean'])
        w.writerow([*k,a,b,b-a])


def chart(ax,kind):
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
    y=np.arange(5)
    if kind in ['belief','noise']:
        ax.set_yticks(y,labels[1:])
        ax.set_ylim(4.55,-.6)
        ax.set_xlim(0,103)
        ax.set_xticks([0,25,50,75,100])
        ax.xaxis.set_major_formatter(PercentFormatter(100,0))
        ax.grid(axis='x',color='#e1e8e6')
        for j,(measure,noise,label,color) in enumerate([
            ('accuracy',0,'Correct answers' if kind=='belief' else 'Clean signals',teal),
            ('exact',0,'Exact belief reports',plum) if kind=='belief' else ('accuracy',.1,'10% of signals flipped',ochre)]):
            yy=y-.17+j*.34
            x=np.array([val(m,measure,noise)*100 for m in names[1:]])
            ax.barh(yy,x,height=.28,color=color,label=label)
            for xi,yi in zip(x,yy):
                inside=xi>28
                ax.text(xi+(-1 if inside else 1),yi,f'{xi:.2f}%',ha='right' if inside else 'left',
                        va='center',fontsize=9.2,color='white' if inside else ink,fontweight='bold')
        ax.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(-.02,1.0),fontsize=10)
    if kind=='score':
        ax.set_ylim(4.5,-.6)
        ax.set_yticks(y,labels[1:])
        ax.grid(axis='x',color='#e1e8e6')
        ax.set_xlim(.69,.779)
        ax.set_xticks(np.arange(.69,.771,.01))
        ax.axvline(val('grpo','oracle'),ls='--',color=grey)
        for i,m in enumerate(names[1:]):
            x,lo,hi=[val(m,'discounted',field=k) for k in ('mean','low','high')]
            ax.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt='o',ms=8,capsize=5,color=colors[i+1],lw=2)
            ax.text(hi+.0017,i,f'{x:.4f}',va='center',fontsize=10,weight='bold')
        ax.set_xlabel('Discounted success on clean signals     ·     Dashed line marks the optimum of 0.7644',fontsize=10,labelpad=10)
    if kind=='training':
        with (gpu/'training.csv').open() as f:
            rows=list(csv.DictReader(f))
        for i,m in enumerate(names[1:],1):
            series=np.array([float(r['sampled_return']) for r in rows if r['method']==m]).reshape(5,120)
            curve=series.reshape(5,24,5).mean((0,2))
            ax.plot(np.arange(5,121,5),curve,color=colors[i],lw=2,linestyle='--' if m.endswith('line') else '-',label=labels[i])
        ax.set_xlim(0,121)
        ax.set_ylim(.15,.82)
        ax.grid(axis='y',color='#e1e8e6')
        ax.set_ylabel('Mean discounted return')
        ax.set_xlabel('Training phase, averaged in groups of five')
        ax.legend(frameon=False,ncol=3,loc='lower right',fontsize=9)

charts=[
 ('score','GRPO used less evidence and answered more accurately',
  'On clean held-out tasks, GRPO used 2.21 probes per episode and REINFORCE used 2.42. GRPO improved discounted success by 0.0558. The paired 95% bootstrap interval was 0.0529 to 0.0578.'),
 ('belief','A correct answer can hide an inaccurate belief',
  'Rewarding belief reports raised exact agreement by 81.17 percentage points for GRPO and 89.28 for EM. Clean answer accuracy changed by less than 0.2 percentage points for either learner.'),
 ('noise','Noisy evidence cut GRPO accuracy by 20.10 points',
  'Training used reliable sensors. At test time each reading flipped independently with 10% probability. GRPO retained a 2.66 percentage point accuracy advantage over REINFORCE.'),
 ('training','RLVB earned higher returns early in training',
  'Each line averages five training seeds over consecutive five-phase windows. The curves show sampled returns during training. The transfer results use exact evaluation of final checkpoints.')]
# Chart exports for reuse at publication resolution.
for kind,title,body in charts:
    fig=plt.figure(figsize=(9.6,4.7))
    ax=fig.add_axes([.185,.18,.78,.67])
    chart(ax,kind)
    fig.text(.025,.94,title,fontsize=16,weight='bold')
    for ext in ('pdf','png'):
        fig.savefig(out/(kind+'.'+ext),dpi=230,facecolor='white')
    plt.close(fig)

def page(n,title,topic):
    fig=plt.figure(figsize=(8.5,11))
    fig.text(.075,.945,'RLVB   /   T4 TRANSFER STUDY',color=teal,weight='bold',size=10)
    fig.text(.925,.945,topic.upper(),ha='right',color=muted,size=9)
    fig.text(.075,.894,title,weight='bold',size=19.5)
    fig.text(.075,.042,'Colab Tesla T4    /    Five training seeds    /    Four-candidate sensor tasks',size=8.6,color=muted)
    fig.text(.925,.042,f'{n}   /   4',ha='right',size=9,color=teal)
    return fig

def body(fig,y,s,width=88):
    fig.text(.075,y,textwrap.fill(s,width),va='top',size=10.5,linespacing=1.45)

def sub(fig,y,s):
    fig.text(.075,y,s,size=13,weight='bold',color=teal)

def table(fig,heads,rows,top,step,xs):
    for i,row in enumerate([heads]+rows):
        y=top-step*i
        for j,(x,item) in enumerate(zip(xs,row)):
            fig.text(x,y,item,ha='left' if j==0 else 'right',va='center',size=9.35,
                     weight='bold' if not i or not j else 'normal',color=teal if not i else ink)
        fig.add_artist(plt.Line2D([.075,.925],[y-step*.49]*2,transform=fig.transFigure,color='#dbe6e3',lw=.75))

with PdfPages(gpu/'report.pdf',metadata={'Title':'RLVB on a Tesla T4 | Verification and transfer results'}) as pdf:
    f=page(1,'What did the agent learn to report?','Main results')
    body(f,.86,'GRPO answered correctly in 99.96% of clean held-out episodes. Its stated set matched the evidence on just 18.69% of turns. Directly rewarding the belief statement raised that agreement to 99.86%, while answer accuracy stayed close to 100%.')
    chart(f.add_axes([.255,.465,.68,.26]),'belief')
    sub(f,.385,'Performance on the two held-out families')
    table(f,['Method','Clean accuracy','Noisy accuracy','Mean probes','Clean score'],
          [[l,f"{val(m,'accuracy'):.2%}",f"{val(m,'accuracy',.1):.2%}",f"{val(m,'probes'):.2f}",f"{val(m,'discounted'):.4f}"] for m,l in zip(names,labels)],
          .348,.0295,[.075,.437,.622,.782,.925])
    body(f,.137,'Mean probes use clean signals. The score gives a correct answer 0.88 raised to the number of probes and an incorrect answer zero. Each family contributes half the mean. All figures on this page come from the GPU run.')
    pdf.savefig(f);plt.close(f)
    f=page(2,'How much did the teacher help?','Study design')
    body(f,.86,'GRPO improved clean discounted success from 0.7008 to 0.7566 over REINFORCE. It used 0.21 fewer probes and improved answer accuracy by 4.56 percentage points. The interval for the paired score difference was 0.0529 to 0.0578.')
    chart(f.add_axes([.255,.545,.66,.21]),'score')
    sub(f,.435,'A controlled comparison of belief rewards')
    body(f,.409,'One Transformer with 9,032 parameters reads the public sensor definitions and the observed signals. It chooses a nonempty set of candidates, then a probe or an answer. REINFORCE rewards the final outcome. GRPO and EM use a teacher that computes the exact posterior at each history.')
    body(f,.302,'For each learner, the action-only and joint conditions differ in whether the reward scores the belief statement. For GRPO, adding belief supervision reduced the mean clean score by 0.0010. Its paired interval ran from −0.0019 to −0.0002. The main gain was in reporting accuracy.')
    sub(f,.18,'What the intervals cover')
    body(f,.155,'The error bars show 95% percentile intervals from 10,000 resamples of five seeds. Comparisons pair initial weights within seeds. These descriptive intervals capture variation across training runs on fixed tasks. They exclude uncertainty from selecting new task families.')
    pdf.savefig(f);plt.close(f)
    f=page(3,'What happens when a sensor is wrong?','Robustness')
    body(f,.86,'Each sensor independently flipped its binary reading with 10% probability. The agents trained only on clean readings. GRPO accuracy fell to 79.86%, while GRPO with belief rewards reached 79.93%.')
    chart(f.add_axes([.255,.48,.68,.265]),'noise')
    sub(f,.40,'How the transfer test works')
    body(f,.376,'Each task hides one of four candidates. A balanced probe separates two candidates from the other two. The 32 training layouts have one or two balanced probes. Another 16 layouts use these counts with new configurations. The primary test uses 16 layouts with no balanced probes and 16 with three.')
    body(f,.266,'Exact evaluation propagates probabilities across the possible observation records. Under noise, every candidate retains some probability. The evaluation therefore omits exact set agreement and compares the implied probability forecast with the Bayesian posterior instead.')
    sub(f,.155,'Limits of the result')
    body(f,.132,'The small, structured tasks supply per-candidate signal comparisons and have near-ceiling clean scores. The study does not establish transfer to free-form language tasks or reproduce the benchmark scores in Sin et al. (arXiv 2611.32884v2).')
    pdf.savefig(f);plt.close(f)
    f=page(4,'Do the checkpoints reproduce the results?','Verification')
    body(f,.86,'The Colab archive records a Tesla T4 with CUDA 13.0 and PyTorch 2.14.1. All 30 checkpoints loaded on CPU, including five untrained controls. Across 240 evaluation rows, the maximum absolute accuracy difference was 0.000561 percentage points.')
    sub(f,.746,'Independent training runs on the same task panels')
    table(f,['Method','CPU clean','T4 clean','CPU noisy','T4 noisy'],
          [[l]+[f"{val(m,'accuracy',n,d):.2%}" for n in (0.,.1) for d in (C,G)] for m,l in zip(names,labels)],
          .709,.03,[.075,.439,.59,.768,.925])
    body(f,.497,'This table compares separately trained models. Random draws and software versions differ across devices, so the differences cannot be attributed to hardware alone. The archive has no elapsed-time measurements for comparing speed.')
    sub(f,.39,'Checks performed')
    body(f,.36,'All six archived Python modules matched the project sources. Layouts matched the CPU experiment. Every training condition contained 120 phases for each of five seeds, giving 3,000 phase records. Recomputing the bootstrap summary reproduced all 468 rows.')
    body(f,.257,'Each phase sampled 96 episodes. GRPO and EM sampled 24 alternatives per visited history and allowed up to two optimization steps. REINFORCE used one update. The episode budget was shared, but the amount of optimization and teacher supervision differed.')
    sub(f,.145,'Reproduce the check')
    f.text(.075,.114,'python -m study.audit gpu_results',size=11,fontfamily='DejaVu Sans Mono')
    f.text(.075,.085,'Sources: gpu_results/metrics.csv, training.csv, summary.csv, manifest.json and study_results/summary.csv.',size=8.5,color=muted)
    pdf.savefig(f);plt.close(f)

# A self-contained presentation mode for the research dashboard.
html="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RLVB · Study briefing</title>
<style>
body{margin:0;background:#f4f6f3;font:18px/1.45 system-ui;color:#152f35}
main{max-width:1160px;margin:auto;background:white;min-height:100vh}
article{padding:3vh 5%;display:none}
article.active{display:block}
img{display:block;max-height:66vh;max-width:100%;margin:auto}
p{margin:2vh auto;max-width:960px;font-size:clamp(16px,2.4vh,25px)}
nav{padding:14px 5%;border-bottom:1px solid #dbe6e3;display:flex;gap:15px;align-items:center;flex-wrap:wrap}
a,button{font:600 15px system-ui;color:#00705d;border:0;background:white;cursor:pointer;text-decoration:none}
button:disabled{color:#82938e;cursor:default}
#counter{margin-right:auto}
</style><main><nav><a id="home" href="/gpu">RLVB · Tesla T4 results</a>
<span id="counter"></span><button id="back">← Previous</button><button id="next">Next →</button></nav>"""
for kind,title,body in charts:
    image=base64.b64encode((out/(kind+'.png')).read_bytes()).decode()
    html+=f'<article><img alt="{title}" src="data:image/png;base64,{image}"><p>{body}</p></article>'
html+="""</main><script>
const slides=[...document.querySelectorAll('article')];
const el=id=>document.getElementById(id);
if(location.protocol==='file:')el('home').href='index.html';
let index=0;
function show(n){
 index=Math.max(0,Math.min(n,slides.length-1));
 slides.forEach((s,i)=>s.classList.toggle('active',i===index));
 el('counter').textContent=(index+1)+' / '+slides.length;
 el('back').disabled=index===0;el('next').disabled=index===slides.length-1
}
el('next').onclick=()=>show(index+1);
el('back').onclick=()=>show(index-1);
document.onkeydown=e=>{if(e.key==='ArrowRight')show(index+1); if(e.key==='ArrowLeft')show(index-1)};
show(0)</script></html>"""
(gpu/'present.html').write_text(html,encoding='utf-8')
