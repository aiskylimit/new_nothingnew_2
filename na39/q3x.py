import glob, os
from common import BASE, h, sha_file
def load_mc(name):
    import pandas as pd
    f = sorted(glob.glob(os.path.join(BASE, 'x', name, '*.parquet')))
    assert len(f) == 1, f
    out = []
    for r in pd.read_parquet(f[0]).to_dict('records'):
        t = [str(x) for x in r['choices']['text']]
        lab = [str(x) for x in r['choices']['label']]
        if len(t) == 4 and str(r['answerKey']) in lab:
            out.append({'id': str(r['id']), 'q': str(r.get('question') or r.get('question_stem')), 'opt': t, 'gold': lab.index(str(r['answerKey']))})
    out.sort(key=lambda r: h('mc23', name, r['id']))
    return out, sha_file(f[0])


