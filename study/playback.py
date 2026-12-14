"""Export greedy playback from all T4 Transformer checkpoints, using clean layouts."""
from pathlib import Path
import json
import numpy as np
import torch

from .tasks import POW, public
from .policy import Policy
from rlvb.worlds import CASES, catalogue
from dataclasses import asdict


@torch.no_grad()
def build(folder):
    root = Path(folder)
    config = json.loads((root/'manifest.json').read_text())
    labels = {"grpo_line":"GRPO + belief", "grpo":"GRPO", "em_line":"EM + belief",
              "em":"EM", "reinforce":"REINFORCE", "untrained":"Untrained"}
    details = {"untrained":"The initial Transformer before training.",
               "reinforce":"Only the final outcome and number of probes affect the reward."}
    for method in ("em","grpo"):
        details[method] = "The teacher scores each action. The agent also states a belief."
        details[method+"_line"] = "The teacher scores each action and the stated belief."
    data = {"tasks":[asdict(c) for c in CASES], "models":{}}
    x = public(np.array([c.positive for c in CASES]),'cpu')
    states = catalogue()
    opts = []
    for name,label in labels.items():
        opts.append(f'<option value="{name}">{label}</option>')
        for seed in config['seeds']:
            model = Policy().eval()
            model.load_state_dict(torch.load(root/f'{name}-{seed}.pt',map_location='cpu',weights_only=True))
            prob = model(x.flatten(0,1)).exp().view(3,81,15,8)
            moves = {}
            for task,h in states:
                state = sum((2 if v>0 else int(v<0))*p for v,p in zip(h,POW))
                joint = prob[task,state]
                b = int(joint.sum(1).argmax())
                a = int(joint[b].argmax())
                assert a>=4 or h[a]==0
                moves[','.join(map(str,(task,*h)))]=[b+1,a]
            data['models'][name+'-'+str(seed)] = dict(moves=moves)
    html = (Path(__file__).resolve().parents[1]/'demo/template.html').read_text()
    def replace_between(text,start,end,replacement):
        i=text.index(start)
        return text[:i]+replacement+text[text.index(end,i):]
    html = replace_between(html, '<button id="play"', '<a id="study"', '')
    html = replace_between(html,'<section id="results"', '<script>', '</main></div>\n')
    html = replace_between(html,'<option value="em">','<option value="human">',''.join(opts))
    html = replace_between(html,'const names=', 'let task=', 'const detail='+json.dumps(details)+';\n')
    html = replace_between(html,'const filters=', 'function art(', '')
    html = replace_between(html,'function tab(results)', '</script>', 'reset();\n')
    html = html.replace("mode='em'", "mode='grpo_line'").replace('models[mode]',"models[mode+'-'+el('seed').value]")
    html = html.replace('el(\'study\').hidden=true;', "el('study').href='index.html';").replace('href="/study"', 'href="/gpu"')
    html = html.replace('RLVB · Evidence lab','RLVB · T4 playback')
    html = html.replace('<p id="about"', '<label for="seed">Training seed</label><select id="seed">'+
                        ''.join(f'<option>{s}</option>' for s in config['seeds'])+'</select><p id="about"')
    html = html.replace("el('mode').onchange", "el('seed').onchange=()=>reset();\nel('mode').onchange")
    html = html.replace('Greedy playback picks', 'These three examples illustrate the T4 models. The study evaluates separate layout panels. Greedy playback picks')
    (root/'play.html').write_text(html.replace('/*DATA*/',json.dumps(data)), encoding='utf-8')


if __name__ == '__main__':
    import sys
    torch.set_num_threads(1)
    build(sys.argv[1])
