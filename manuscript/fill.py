"""Fill the manuscript templates from the released result files and write a traceability index.
Every {{expression}} in a template is evaluated with the helpers below; each helper reads one result file, and the index records
the expression, the value written and the file it came from. Usage: python fill.py <results_dir> <template> <out.md> <index.csv>"""
import sys, os, re, json, csv

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
FILES = {
    'E': 'final/corrected_config.json', 'EA': 'final/corrected_config_attn.json', 'D': 'final/fixed_bank.json', 'U': 'universe_substitution_online.json',
    'UW': 'universe_substitution.json', 'FIG': 'final/corrected_config/figure_data.json', 'SC': 'final/corrected_config_stream_calibrated.json', 'CF': 'final/corrected_families.json'}
J = {}
for k, f in FILES.items():
    p = os.path.join(RES, f)
    J[k] = json.load(open(p)) if os.path.exists(p) else {}
SRC = []
MINUS = '\u2212'


def f3(v, sign=False, nd=3):
    s = f'{abs(v):.{nd}f}'
    if v < 0 and float(s) != 0: return MINUS + s
    if sign: return '+' + s
    return s


def rng(c, nd=3): return f'{f3(c[0], nd=nd)} to {f3(c[1], nd=nd)}'


def get(key, *path):
    v = J[key]
    for p in path: v = v[p]
    SRC.append(FILES[key] + ' :: ' + ' / '.join(map(str, path))); return v


# helpers used in templates ------------------------------------------------------------------------------------------------------
def A(m, s='D1'): return f3(get('E', 'models', m, s, 'auc'))
def ACI(m, s='D1'): return rng(get('E', 'models', m, s, 'ci'))
def C(m, s='D1'):
    c = get('E', 'contrasts', f'caft - {m}', s); return f"{f3(c['delta'], True)} ({rng(c['ci'])})"
def Cs(m, s='D1'):
    c = get('E', 'contrasts', f'caft - {m}', s); return f"{f3(c['delta'], True)}; 95% CI {rng(c['ci'])}"
def Ci(m, s='D1'): return rng(get('E', 'contrasts', f'caft - {m}', s, 'ci'))
def NOs(*p):
    v = get('E', 'no_overlap', *p); return f"{f3(v['delta'], True)}; 95% CI {rng(v['ci'])}"
def SENSP(m): return f"{100 * get('E', 'sensitivity_at_80_specificity', 'point', m):.0f}%"
def SENSDP():
    c = get('E', 'sensitivity_at_80_specificity', 'caft_minus_standard'); return f"{100 * c['delta']:.0f} percentage points (95% CI {100 * c['ci'][0]:.0f} to {100 * c['ci'][1]:.0f})"
def Cd(m, s='D1'): return f3(get('E', 'contrasts', f'caft - {m}', s, 'delta'), True)
def Cn(m, s='D1'): return f3(-get('E', 'contrasts', f'caft - {m}', s, 'delta'), True)  # model minus CAFT
def HP(fam, i, key='p_holm'):
    v = get('E', fam, i, key); return '< 0.001' if v < 0.001 else f'= {v:.3f}'
def HPv(fam, i, key='p_holm'):
    v = get('E', fam, i, key); return '<0.001' if v < 0.001 else f'{v:.3f}'
def SUP(fam, i): return 'supported' if get('E', fam, i, 'supported') else 'not supported'
def SENS(m): return f"{get('E', 'sensitivity_at_80_specificity', 'point', m):.2f}"
def SENSD():
    c = get('E', 'sensitivity_at_80_specificity', 'caft_minus_standard'); return f"{f3(c['delta'], True, 2)} ({rng(c['ci'], 2)})"
def ST(m, *p, nd=3):
    v = get('E', 'stream', m, *p); return f3(v, nd=nd) if isinstance(v, float) else f'{v:,}'
def SCAL(m, tag, key, nd=3, sign=False): return f3(get('SC', m, tag, key), sign=sign, nd=nd)
def STD(k):
    c = get('E', 'stream', 'caft - rf_perf', k); return f"{f3(c['delta'], True)} ({rng(c['ci'])})"
def NO(*p, nd=3):
    v = get('E', 'no_overlap', *p)
    if isinstance(v, dict) and 'delta' in v: return f"{f3(v['delta'], True)} ({rng(v['ci'])})"
    return f3(v, nd=nd) if isinstance(v, float) else str(v)
def ATT(k, elig, key, nd=3):
    v = get('EA', f'k={k}|{elig}', key)
    if key == 'participants_attention_larger': return str(int(v))
    if key in ('wilcoxon_p', 'signflip_p'): return '<0.001' if float(v) < 0.001 else f'{float(v):.3f}'
    if key == 'participants_larger_per_seed':
        vv = json.loads(v) if isinstance(v, str) else v; return f'{min(vv)} to {max(vv)}'
    return f3(float(v), nd=nd)
def DD(*p, nd=3, sign=False):
    v = get('D', *p)
    if isinstance(v, dict) and 'delta' in v: return f"{f3(v['delta'], True)} ({rng(v['ci'])})"
    if isinstance(v, list): return rng(v)
    return f3(v, sign=sign, nd=nd) if isinstance(v, float) else str(v)
def CFC(*p, pre=False):
    c = get('CF', *p); return f"{f3(c['delta'], True)}; 95% CI {rng(c['ci'])}" if pre else f"{f3(c['delta'], True)} ({rng(c['ci'])})"
def CFV(*p): return f3(get('CF', *p))
def CFD(*p): return f3(get('CF', *p, 'delta'), True)
def RAW(key, *p): return get(key, *p)


def fill(tpl, out, index):
    t = open(tpl, encoding='utf-8').read(); rows = []

    def sub(mo):
        expr = mo.group(1); n0 = len(SRC); val = str(eval(expr))
        rows.append([expr, val, '; '.join(SRC[n0:])]); return val
    o = re.sub(r'\{\{(.+?)\}\}', sub, t)
    open(out, 'w', encoding='utf-8').write(o)
    with open(index, 'a', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        for r in rows: w.writerow([os.path.basename(tpl)] + r)
    print(tpl, len(rows), 'values filled')


if __name__ == '__main__':
    fill(sys.argv[2], sys.argv[3], sys.argv[4])
