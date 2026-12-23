import hashlib
import json
import os
import re
import string
RUNV = 'slate19'
BASE = os.environ.get('LP_BASE', os.path.abspath('work'))
MODELS, DATA = (os.path.join(BASE, 'models'), os.path.join(BASE, 'data'))
OUT = os.environ.get('LP_OUT', os.path.join(BASE, 'out'))
MODEL_REPOS = {'ouro26': ('ByteDance/Ouro-2.6B', '1ed04250da1a9936042725d302e81c8fa2ab5abd'), 'ouro14': ('ByteDance/Ouro-1.4B', '574fa66cb8bf5abdc979642d01cf2b79b16bfab1'), 'judge': ('mistralai/Mistral-Small-3.1-24B-Instruct-2503', '6422280d08bb8453a133c022ef110d6fdef41559')}
DATASETS = {'popqa': ('akariasai/PopQA', '098765c79ea10a2cb19c828324e33281b8336ec0', ['test.tsv']), 'novelty-bench': ('yimingzhang/novelty-bench', '8d78adfc3896716724c6d8a8ad202bc77b8e3dff', ['*.parquet']), 'infinite-chats-eval': ('liweijiang/infinite-chats-eval', '1f493be0c11cd20ef9fcb8d1f146fd2e7fc8889e', ['*.parquet']), 'oasst2': ('OpenAssistant/oasst2', '179dd21fc55192153d94adb0e0ce8f69e222bf75', ['*.parquet'])}
PROTOQA_COMMIT = 'c6c5696cd0cc18d990499a431c2923cef8003104'
PROTOQA_FILES = {'dev.scraped.jsonl': 'ed2d094741de9e7eae0091eaeeca8a94104aa49792efdd75bed91d3ab6177576', 'dev.crowdsourced.jsonl': 'cd3bec04e9ec9294ebf5b75eda6eb0d5abcffec926407eaf852be9c744c67ce5'}
SIZES = {'ouro26': '2.6B', 'ouro14': '1.4B'}
STOP_IDS = (0, 2)
A_SUFFIX = 'Answer with one short answer only, without explanation.'
A_DEPTHS = (2, 3, 4)
A_MAX_NEW = 16
A_S5 = {'lam': 0.2, 'alpha': 0.1, 'lo': 1}
A_N_REFS = 4
B_SUFFIX = 'Give one short answer only.'
B_TOP_P = 0.95
B_SHORT_MAX_NEW = 12
B_SHORT_PAIRS = 8
B_OPEN_MAX_NEW = 384
B_OPEN_PAIRS = 2
B_OPEN_N = 300
B_H = 32
B_TOPK_ORDER = 64
B_CELLS_SHORT = ['c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8']
B_CELLS_OPEN = ['c1', 'c3', 'c4', 'c6']

def model_path(key):
    return os.path.join(MODELS, key)

def h(*parts):
    return hashlib.sha256('|'.join((str(p) for p in parts)).encode()).hexdigest()

def hint(*parts):
    return int(h(*parts), 16)

def hunif(*parts):
    return ((hint(*parts) >> 204) + 0.5) / float(1 << 52)

def sha_file(path):
    x = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            x.update(b)
    return x.hexdigest()

def sha_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    os.replace(tmp, path)

def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
_ART = re.compile('\\b(a|an|the)\\b')
_PUNCT = re.compile('[' + re.escape(string.punctuation) + ']')

def norm_answer(t):
    t = _PUNCT.sub(' ', t.strip().casefold())
    t = _ART.sub(' ', t)
    return re.sub('\\s+', ' ', t).strip()

def chat_ids(tok, user_text):
    s = tok.apply_chat_template([{'role': 'user', 'content': user_text}], add_generation_prompt=True, tokenize=False)
    return tok(s, add_special_tokens=False)['input_ids']

def load_tok(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)
HERE = os.path.dirname(os.path.abspath(__file__))
V_OURO = 49152
VORD_SHA256 = {'ouro26': '8426958192e22989dac5c76eb36e3964e148679085644b4788dfd3014503fd57', 'ouro14': 'fbb7d3031a76f3673812db847954a8144d9340760451ac9f6f4fdc0cab753d47'}
_CODE = []

def code_digest():
    if not _CODE:
        x = hashlib.sha256()
        names = sorted((f for f in os.listdir(HERE) if f.endswith('.py') and f not in ('queue_run.py', 'verify.py')))
        for n in names:
            x.update(n.encode() + b'\x00' + sha_file(os.path.join(HERE, n)).encode() + b'\n')
        _CODE.append(x.hexdigest())
    return _CODE[0]

def run_flags():
    return {k: os.environ.get(k, '') for k in ('LP_SMOKE', 'LP_SMOKE_LIMIT', 'LP_CPU', 'LP_JUDGE_BACKEND', 'LP_KV_TOKENS')}

def meta_path(path):
    return (path[:-6] if path.endswith('.jsonl') else path) + '.meta.json'

def _rel(p):
    return os.path.relpath(p, OUT)

def finalize(path, inputs, args, **extra):
    write_json(meta_path(path), {'sha256': sha_file(path), 'inputs': {_rel(i): sha_file(i) for i in inputs}, 'args': args, 'code': code_digest(), 'flags': run_flags(), **extra})

def out_ok(path, inputs, args):
    mp = meta_path(path)
    if not (os.path.exists(path) and os.path.exists(mp)):
        return False
    try:
        m = json.load(open(mp))
    except (OSError, json.JSONDecodeError):
        return False
    return m.get('sha256') == sha_file(path) and m.get('args') == args and (m.get('code') == code_digest()) and (m.get('flags') == run_flags()) and (m.get('inputs') == {_rel(i): sha_file(i) for i in inputs})

def meta_ok(path, expect_args=None):
    mp = meta_path(path)
    try:
        m = json.load(open(mp))
        if not (m.get('sha256') == sha_file(path) and m.get('code') == code_digest() and (m.get('flags') == run_flags())):
            return False
        for rel, sha in (m.get('inputs') or {}).items():
            q = os.path.join(OUT, rel)
            if not os.path.exists(q) or sha_file(q) != sha:
                return False
        return all((m.get('args', {}).get(k) == v for k, v in (expect_args or {}).items()))
    except (OSError, json.JSONDecodeError, AttributeError):
        return False

def vord_path(model):
    return os.path.join(BASE, 'vords', f'{model}.npy')

def check_vord(model):
    import numpy as np
    p = vord_path(model)
    if not os.path.exists(p):
        raise SystemExit(f'vord missing: {p}')
    want = VORD_SHA256.get(model)
    if want is None and (not os.environ.get('LP_SMOKE')):
        raise SystemExit(f'vord sha256 for {model} is not pinned in common.VORD_SHA256')
    if want is not None and sha_file(p) != want:
        raise SystemExit(f'vord {p} sha256 mismatch')
    t = np.load(p)
    if t.dtype.kind not in 'iu' or t.shape != (V_OURO,) or (not np.array_equal(np.sort(t), np.arange(V_OURO))):
        raise SystemExit(f'vord {p} is not an integer permutation of 0..{V_OURO - 1}')
    return t
