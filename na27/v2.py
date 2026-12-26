"""are the written tokens the top choice of one plain pass (math kernel)? 64 answers per instruction. usage: v2.py --model <name>"""
import argparse, json, os
import torch
import f1
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
a = ap.parse_args()
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(os.path.join(f1.BASE, 'models', a.model), dtype=torch.bfloat16).to('cuda').eval()
R = [json.loads(l) for l in open(os.path.join(f1.OUT, 'k', a.model, 'greedy.jsonl'))]
for v in ('std', 'b1', 'b2', 'b3'):
    b, n = f1.off(m, [(r['p'], r['y']) for r in R if r['v'] == v])
    f1.log(f'{v}: tokens off the one-pass choice {b}/{n}')
