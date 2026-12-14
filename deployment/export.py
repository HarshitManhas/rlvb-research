"""Export the 30 research checkpoints and the UI to a server-only ES module."""
from pathlib import Path
import shutil,re,base64,json,torch
from tempfile import TemporaryDirectory
src = Path(__file__).resolve().parents[1]
build = TemporaryDirectory()
dest=Path(build.name)
def write(path,doc):
    p=dest/path
    p.parent.mkdir(parents=True,exist_ok=True)
    doc=doc.replace('</style>', """
body{font-size:1rem}
select{appearance:none;background:white url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'%3E%3Cpath d='m4 6 4 4 4-4' stroke='%23172b30' stroke-width='1.8' fill='none'/%3E%3C/svg%3E") right .7rem center no-repeat!important;padding-right:2.25rem!important}
label,.tag{font-size:.875rem;letter-spacing:.6px}
label[for=seed]{display:block;margin:12px 0 5px}
button,select,a,nav a,.row span,.hint,.small,.row button,td,th,.num{font-size:.875rem}
:focus-visible{outline:3px solid #6650b5;outline-offset:3px}
nav a:hover{background:#e1f6ed}
@media(max-width:540px){nav{gap:6px}nav a{margin:0;font-size:.875rem;padding:7px 10px}.tile{font-size:.8rem}.wrap{padding:0 12px}aside .tag,.kicker{font-size:.8rem}.actions{gap:6px}.row{gap:8px}.row span{font-size:.82rem}}
</style>""")
    doc=doc.replace(' →</button>','</button>').replace(' →\'','\'').replace('← Previous','Previous').replace('Next →','Next').replace('↺ Same case','Restart case').replace('New case ＋','New case')
    p.write_text(doc)
for gpu,dst in [(True,'results/index.html'),(False,'cpu/index.html')]:
    html=(src/('gpu_results' if gpu else 'study_results')/'index.html').read_text()
    other='<a href="/cpu/">CPU results</a>' if gpu else '<a href="/results/">T4 results</a>'
    html=re.sub('<header>.*?</header>','<header><nav><b>RLVB · Transfer study</b><a id="lab" href="/">Playground</a>'+other+'<a href="/report.pdf">Report</a><a href="/present/">Present</a></nav></header>',html)
    html=html[:html.index("if(location.protocol")]+"const cfg=study.config;\n"+html[html.index("$('run').textContent"):]
    write(dst,html)
pr=(src/'gpu_results/present.html').read_text().replace('href="/gpu"','href="/results/"')
pr=pr.replace("if(location.protocol==='file:')el('home').href='index.html';","")
write('present/index.html',pr)
shutil.copyfile(src/'gpu_results/report.pdf',dest/'report.pdf')

base=src/'deployment'
ui=dest
game=(base/'lab.html').read_text()
pages={'/':game,**{'/'+p:(ui/p/'index.html').read_text() for p in ['cpu','results','present']}}
gpu=src/'gpu_results'
weights={}
for path in sorted(gpu.glob('*.pt')):
 state=torch.load(path,map_location='cpu',weights_only=True)
 packed=b''.join(v.numpy().astype('<f4').tobytes() for k,v in state.items() if k!='sets')
 assert len(packed)==9032*4
 weights[path.stem]=base64.b64encode(packed).decode()
assert len(weights)==30
src=(base/'inference.mjs').read_text()
for k,v in [('pages',pages),('report',base64.b64encode((ui/'report.pdf').read_bytes()).decode()),('weights',weights)]:
 src+='\nconst '+k+'='+json.dumps(v,ensure_ascii=False)+';\n'
(base/'worker.mjs').write_text(src)
build.cleanup()
