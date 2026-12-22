"""make_prompts.py <r1 out/prompts> <r2 out/prompts>: dev questions only"""
import os, shutil, sys
from common import read_jsonl, write_jsonl
a, b = sys.argv[1:]
write_jsonl(os.path.join(b, 'popqa_dev.jsonl'), [q for q in read_jsonl(os.path.join(a, 'popqa.jsonl')) if q['split'] == 'dev'])
shutil.copyfile(os.path.join(a, 'protoqa_scraped.jsonl'), os.path.join(b, 'protoqa_scraped.jsonl'))
