import gzip
import json

import pytest

import link_checker


@pytest.fixture(autouse=True)
def tiny_data(tmp_path, monkeypatch):
    (tmp_path / 'top_sites.txt').write_text('google.com\npaypal.com\ngithub.com\namazon.com\n')
    with gzip.open(tmp_path / 'bad_hosts.txt.gz', 'wt') as f:
        f.write('evil-login.example\n')
    monkeypatch.setattr(link_checker, 'MODEL_DIR', str(tmp_path))
    link_checker._data.clear()
    yield
    link_checker._data.clear()


def test_known_bad_host_is_dangerous():
    r = link_checker.check_link('http://evil-login.example/verify')
    assert r['verdict'] == 'DANGEROUS' and r['known_bad']


def test_well_known_site_is_not_flagged():
    assert link_checker.check_link('https://www.google.com/search?q=x')['verdict'] == 'WELL-KNOWN SITE'


def test_brand_lookalike_with_login_is_flagged():
    r = link_checker.check_link('http://paypal-secure-login.xyz/verify/account')
    assert r['verdict'] in ('DANGEROUS', 'SUSPICIOUS') and any('imitates' in x for x in r['reasons'])


def test_ip_address_is_suspicious():
    assert link_checker.check_link('http://203.0.113.9/login')['verdict'] in ('SUSPICIOUS', 'DANGEROUS')


def test_plain_unknown_site_says_no_red_flags_not_safe():
    r = link_checker.check_link('https://my-small-shop.in')
    assert r['verdict'] == 'NO RED FLAGS'


@pytest.mark.parametrize('bad', ['', '   ', 'not a link', 'ftp://example.com', 'http://localhost'])
def test_rejects_non_links(bad):
    with pytest.raises(ValueError):
        link_checker.check_link(bad)


def test_model_score_pure_python():
    model = {'ngram': [3, 3], 'vocab': {'^ab': 0, 'abc': 1}, 'idf': [1.0, 1.0], 'coef': [2.0, 2.0], 'intercept': 0.0}
    assert link_checker.model_score('abc', model) > 0.9
    json.dumps(model)
