"""Link safety check: known-bad list, well-known-site list, a trained hostname model and simple red-flag rules.

Honest scope: it judges the web ADDRESS only (it does not open the page). Measured on domains the model never saw
(tools/build_link_model.py): AUC 0.93; at a 1% false-alarm rate on real sites it catches about 59% of phishing hosts.
So "NO RED FLAGS" never means "safe". It is advice, not a guarantee.
"""
import gzip
import json
import math
import os
import re
import threading
from urllib.parse import urlparse

MODEL_DIR = os.environ.get('LINK_MODEL_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))
_lock = threading.Lock()
_data = {}

SUSPICIOUS_TLDS = {'zip', 'mov', 'xyz', 'top', 'click', 'country', 'gq', 'tk', 'ml', 'cf', 'ga', 'work', 'support', 'rest', 'icu', 'cyou', 'buzz'}
LOGIN_WORDS = ('login', 'signin', 'sign-in', 'verify', 'secure', 'account', 'update', 'confirm', 'wallet', 'password', 'bank')
SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'is.gd', 'cutt.ly', 'rebrand.ly', 'ow.ly', 'shorturl.at'}
MODEL_DANGER = 0.970      # ~0.1% of real sites flagged on held-out domains
MODEL_WARN = 0.903        # ~1% of real sites flagged


def reg_domain(host):
    p = host.split('.')
    return '.'.join(p[-3:]) if len(p) >= 3 and p[-2] in ('co', 'com', 'org', 'net', 'gov', 'ac') else '.'.join(p[-2:])


def _load():
    with _lock:
        if _data:
            return _data
        def path(n):
            return os.path.join(MODEL_DIR, n)
        _data['model'] = None
        if os.path.exists(path('link_model.json.gz')):
            with gzip.open(path('link_model.json.gz'), 'rt') as f:
                _data['model'] = json.load(f)
        _data['bad'] = set()
        if os.path.exists(path('bad_hosts.txt.gz')):
            with gzip.open(path('bad_hosts.txt.gz'), 'rt') as f:
                _data['bad'] = set(f.read().split())
        top = []
        if os.path.exists(path('top_sites.txt')):
            top = open(path('top_sites.txt')).read().split()
        _data['top'] = set(top)
        brands = {}
        for d in top[:300]:
            name = d.split('.')[0]
            if len(name) >= 5 and name.isalpha():
                brands.setdefault(name, d)
        _data['brands'] = brands
    return _data


def model_score(host, model):
    if not model:
        return None
    s = '^' + host.lower() + '$'
    lo, hi = model['ngram']
    counts = {}
    vocab = model['vocab']
    for n in range(lo, hi + 1):
        for i in range(len(s) - n + 1):
            j = vocab.get(s[i:i + n])
            if j is not None:
                counts[j] = counts.get(j, 0) + 1
    if not counts:
        return 0.5
    idf, coef = model['idf'], model['coef']
    vals = {j: (1.0 + math.log(c)) * idf[j] for j, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
    z = sum(v / norm * coef[j] for j, v in vals.items()) + model['intercept']
    return 1.0 / (1.0 + math.exp(-max(min(z, 30), -30)))


def check_link(url):
    """Returns {verdict, risk, reasons, host, model_score, known_bad, known_site}. Verdicts:
    DANGEROUS, SUSPICIOUS, NO RED FLAGS, WELL-KNOWN SITE. Raises ValueError for text that is not a web address."""
    raw = (url or '').strip()
    if not raw or len(raw) > 2048:
        raise ValueError('Provide a link (up to 2048 characters)')
    if not re.match(r'^[a-z][a-z0-9+.-]*://', raw, re.I):
        raw = 'http://' + raw
    try:
        p = urlparse(raw)
        host = (p.hostname or '').lower().strip('.')
    except ValueError:
        raise ValueError('That does not look like a web address')
    if p.scheme not in ('http', 'https') or not host or ('.' not in host and not re.match(r'^[0-9a-f:]+$', host)):
        raise ValueError('That does not look like a web address')

    d = _load()
    reasons, flags = [], 0
    reg = reg_domain(host)
    known_bad = host in d['bad'] or (reg in d['bad'] and reg not in d['top'])
    known_site = reg in d['top'] and host not in d['bad']
    score = model_score(host, d['model'])

    if known_bad:
        reasons.append('This address appears on a public list of phishing or malware sites')
    ip_host = bool(re.match(r'^\d{1,3}(\.\d{1,3}){3}$', host)) or ':' in host
    if ip_host:
        flags += 1; reasons.append('The address is a bare IP number, not a normal website name')
    if '@' in (p.netloc or ''):
        flags += 1; reasons.append('The link contains "@", a trick used to hide the real destination')
    if 'xn--' in host:
        flags += 1; reasons.append('The name uses look-alike international characters (punycode)')
    if host.count('.') >= 4:
        flags += 1; reasons.append('Unusually many subdomains')
    if host in SHORTENERS:
        flags += 2; reasons.append('A link shortener hides the real destination')
    if host.split('.')[-1] in SUSPICIOUS_TLDS and not known_site:
        flags += 1; reasons.append(f'.{host.split(".")[-1]} is a domain ending often used in scams')
    if host.count('-') >= 3:
        flags += 1; reasons.append('Many hyphens in the name')
    if p.scheme == 'http' and not known_site:
        reasons.append('The link is not encrypted (http, not https)')
    if any(w in (p.path + '?' + (p.query or '')).lower() for w in LOGIN_WORDS) and not known_site:
        flags += 1; reasons.append('The path asks for a login, account or payment step')
    spoof = None
    if not known_site and not ip_host:
        for brand, real in d['brands'].items():
            if brand in host.replace('-', '') and reg != real and not reg.startswith(brand + '.'):
                spoof = (brand, real); break
    if spoof:
        flags += 2; reasons.append(f'The name imitates "{spoof[0]}" but is not {spoof[1]}')
    if score is not None and not known_site and score >= MODEL_WARN:
        reasons.append(f'The name looks like known phishing sites (model score {score:.2f})')

    if known_bad or (score is not None and score >= MODEL_DANGER and flags >= 1) or (spoof and flags >= 3):
        verdict = 'DANGEROUS'
    elif known_site and flags == 0:
        verdict = 'WELL-KNOWN SITE'
        reasons.append('Among the 5,000 most visited sites (this does not check the exact page)')
    elif flags >= 2 or (score is not None and score >= MODEL_WARN) or spoof:
        verdict = 'SUSPICIOUS'
    else:
        verdict = 'NO RED FLAGS'
        reasons.append('Nothing unusual in the address. A new scam site can still look clean: do not enter passwords unless you trust it')
    return {'verdict': verdict, 'host': host, 'reasons': reasons,
            'model_score': None if score is None else round(score, 4), 'known_bad': known_bad,
            'known_site': known_site, 'red_flags': flags}
