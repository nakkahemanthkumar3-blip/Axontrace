"""Build the link-safety model from free public feeds (runs on GitHub Actions; nothing is stored but the model).

Bad hosts : OpenPhish community feed, URLhaus (if reachable), a Hugging Face phishing-URL set (if reachable)
Good hosts: Tranco top sites
Features  : character n-grams of the HOSTNAME only. Both classes are compared as bare hostnames, because real-site
            lists carry no paths and a model that saw paths would just learn "has a path = phishing".
The split is by registrable domain so the test never contains a domain that was in training.
Output    : models/link_model.json.gz  (pure-Python inference, see link_checker.py)
"""
import csv
import gzip
import io
import json
import os
import random
import re
import sys
import zipfile
from urllib.parse import urlparse

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

random.seed(0)
N_GOOD = int(os.environ.get('N_GOOD', '60000'))
UA = {'User-Agent': 'AxonTrace-linkmodel/1.0'}


def host_of(u):
    u = u.strip()
    if not re.match(r'^[a-z]+://', u, re.I):
        u = 'http://' + u
    try:
        h = (urlparse(u).hostname or '').lower().strip('.')
    except ValueError:
        return ''
    return h


def get(url, **kw):
    r = requests.get(url, timeout=60, headers=UA, **kw)
    r.raise_for_status()
    return r


bad = {}      # source -> set(hosts)
try:
    t = get('https://openphish.com/feed.txt').text.split()
    bad['openphish'] = {host_of(x) for x in t}
except Exception as e:
    print('openphish FAILED:', e)
try:
    t = get('https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-domains-ACTIVE.txt').text.split()
    random.shuffle(t)
    bad['phishing_database'] = {host_of(x) for x in t[:120000]}
except Exception as e:
    print('phishing.database FAILED:', e)


def hf_bad(repo, **kw):
    from datasets import load_dataset
    ds = load_dataset(repo, split='train', **kw)
    cols = ds.column_names
    tc = next(c for c in cols if c.lower() in ('url', 'text', 'urls'))
    lc = next(c for c in cols if 'label' in c.lower() or 'status' in c.lower() or 'type' in c.lower())
    out = set()
    for r in ds:
        lab = r[lc]
        if lab in (1, '1', 'phishing', 'bad', 'malicious', 'defacement', 'malware') or str(lab).lower() == 'phishing':
            out.add(host_of(r[tc]))
    return out


for name, repo, kw in [('hf_pirocheto', 'pirocheto/phishing-url', {}),
                       ('hf_ealvaradob', 'ealvaradob/phishing-dataset', {'name': 'urls', 'revision': 'refs/convert/parquet'}),
                       ('hf_kmack', 'kmack/Phishing_urls', {})]:
    try:
        bad[name] = hf_bad(repo, **kw)
    except Exception as e:
        print(name, 'FAILED:', repr(e)[:160])
bad_hosts = {h for s in bad.values() for h in s if h and '.' in h}
# big shared platforms (github.com, google.com, bit.ly ...) show up in abuse lists because ONE page on them was bad;
# listing the whole site as phishing would be wrong, so anything under a top-10k domain is dropped from the bad set
_tr = list(csv.reader(io.TextIOWrapper(zipfile.ZipFile(io.BytesIO(get('https://tranco-list.eu/top-1m.csv.zip').content)).open('top-1m.csv'))))
TOP10K = {r[1].lower() for r in _tr[:10000]}


def reg_domain(h):      # rough registrable domain: last two labels (three for co.uk-style)
    p = h.split('.')
    return '.'.join(p[-3:]) if len(p) >= 3 and p[-2] in ('co', 'com', 'org', 'net', 'gov', 'ac') else '.'.join(p[-2:])


removed = {h for h in bad_hosts if reg_domain(h) in TOP10K}
bad_hosts -= removed
print('dropped bad hosts under top-10k sites:', len(removed))
print({k: len(v) for k, v in bad.items()}, 'total bad hosts', len(bad_hosts))

z = zipfile.ZipFile(io.BytesIO(get('https://tranco-list.eu/top-1m.csv.zip').content))
rows = list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]))))
good_hosts = [r[1].lower() for r in rows[:N_GOOD * 2]]
random.shuffle(good_hosts)
good_hosts = [h for h in good_hosts if h not in bad_hosts][:N_GOOD]
print('good hosts', len(good_hosts))
if len(bad_hosts) < 1500:
    sys.exit('not enough phishing hosts to train a model; aborting')


hosts = [(h, 1) for h in sorted(bad_hosts)] + [(h, 0) for h in good_hosts]
doms = sorted({reg_domain(h) for h, _ in hosts})
random.shuffle(doms)
test_doms = set(doms[:len(doms) // 5])
train = [(h, y) for h, y in hosts if reg_domain(h) not in test_doms]
test = [(h, y) for h, y in hosts if reg_domain(h) in test_doms]
print('train', len(train), 'test', len(test), 'test phish share', np.mean([y for _, y in test]).round(3))


def fit(data):
    vec = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=3, max_features=150000, sublinear_tf=True, lowercase=True)
    X = vec.fit_transform(['^' + h + '$' for h, _ in data])
    clf = LogisticRegression(max_iter=2000, C=3.0, class_weight='balanced').fit(X, [y for _, y in data])
    return vec, clf


vec, clf = fit(train)
p = clf.predict_proba(vec.transform(['^' + h + '$' for h, _ in test]))[:, 1]
y = np.array([y for _, y in test])
fpr, tpr, thr = roc_curve(y, p)
print(f'held-out-domain AUC {roc_auc_score(y, p):.4f}')
for target in (0.001, 0.01, 0.05):
    i = int(np.searchsorted(fpr, target, side='right')) - 1
    print(f'  real sites flagged {fpr[i]:.4f}  phishing caught {tpr[i]:.3f}  threshold {thr[i]:.3f}')
i = int(np.searchsorted(fpr, 0.01, side='right')) - 1
threshold = float(thr[i])

vec, clf = fit(hosts)       # final model on everything
vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
model = {'ngram': [3, 5], 'vocab': vocab, 'idf': [round(float(x), 5) for x in vec.idf_],
         'coef': [round(float(x), 5) for x in clf.coef_[0]], 'intercept': float(clf.intercept_[0]),
         'threshold_1pct_fp': threshold, 'trained_on': {k: len(v) for k, v in bad.items()},
         'heldout_auc': float(roc_auc_score(y, p))}
os.makedirs('out', exist_ok=True)
with gzip.open('out/link_model.json.gz', 'wt') as f:
    json.dump(model, f)
print('model size', os.path.getsize('out/link_model.json.gz') // 1024, 'KB')
# a small reference snapshot of known-bad hosts for the lookup layer
with gzip.open('out/bad_hosts.txt.gz', 'wt') as f:
    f.write('\n'.join(sorted(bad_hosts)))
with open('out/top_sites.txt', 'w') as f:
    f.write('\n'.join(r[1].lower() for r in rows[:5000]))
