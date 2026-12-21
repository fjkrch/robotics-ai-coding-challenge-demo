"""Release, perimeter, and reproducibility tests. Use a throwaway database."""
import hashlib
import json
import runpy
import zipfile

import pytest
from portal import store
from scripts import build_kit
from test_invariants import clean


def test_login_only_perimeter(clean,monkeypatch):
    def launch():
        return runpy.run_path(str(store.ROOT/"ops/public.py"))["app"]
    monkeypatch.delenv("DANCE_PUBLIC_HOST", raising=False)
    with pytest.raises(RuntimeError,match="hostname"):
        launch()
    monkeypatch.setenv("DANCE_PUBLIC_HOST","dance.example.org")
    app=launch()
    c=app.test_client()
    base="https://dance.example.org"
    for url,status in (("/login",200),("/handoff",302),("/manual",302),
                       ("/static/contestant-handoff.pdf",302),("/static/style.css",200),
                       ("/health",401),("/api/receipts/T01-R1-01",401)):
        r=c.get(url,base_url=base)
        assert r.status_code==status, url
        assert "noindex" in r.headers["X-Robots-Tag"]
    assert c.get("/login",base_url="http://dance.example.org").status_code==400
    assert c.get("/login",base_url="https://other.example.org").status_code==400
    with c.session_transaction(base_url=base) as session:
        token=session["csrf"]
    r=c.post("/login",base_url=base,data={"username":"team01","password":clean[1]["team01"],"csrf":token})
    assert r.status_code==302
    assert c.get("/manual",base_url=base).status_code==200
    assert c.get("/admin",base_url=base).status_code==403


def test_frozen_strict_engine():
    root=store.ROOT/"ops/strict"
    hashes=json.loads((root/"engine-hashes.json").read_bytes())
    for name,digest in hashes.items():
        assert hashlib.sha256((root/"engine"/name).read_bytes()).hexdigest()==digest
    assert (root/"engine/v8_reference.py").read_bytes()==(store.ROOT/"kit/runner-R1.py").read_bytes()
    assert (store.ROOT/"kit/runner.py").read_bytes()!=(store.ROOT/"kit/runner-R1.py").read_bytes()


@pytest.mark.parametrize("rid",["R1","R2"])
def test_zip_is_repeatable_and_rejects_foreign_files(tmp_path,rid):
    first=tmp_path/"a.zip"
    second=tmp_path/"b.zip"
    for p in (first,second):
        build_kit.build(p,rid)
    assert first.read_bytes()==second.read_bytes()
    with pytest.raises(ValueError):
        build_kit.verify(first,"R1" if rid=="R2" else "R2")
    with zipfile.ZipFile(first,"a") as a:
        a.writestr("unexpected.txt",b"unexpected")
    with pytest.raises(ValueError):
        build_kit.verify(first,rid)
