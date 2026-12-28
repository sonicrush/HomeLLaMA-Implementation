"""The phone link on the Mac page (QR code included) and the QR maker itself."""
import json
import urllib.request

import pytest

from homellama.remote import AccessKey, PhoneServer
from homellama.remote import tailscale
from homellama.remote.qr import qr_matrix, qr_svg
from homellama.ui.server import UIServer, Worker


# --- the QR maker ---------------------------------------------------------------------------
def test_qr_sizes_and_finder_patterns():
    assert len(qr_matrix("hi")) == 21                                  # version 1
    m = qr_matrix("https://mm-macbook-pro.tail1a2b3c.ts.net/?k=" + "x" * 24)
    assert len(m) == 37                                                # version 5
    n = len(m)
    for x0, y0 in ((0, 0), (n - 7, 0), (0, n - 7)):                    # three finder squares
        assert all(m[y0][x0 + i] and m[y0 + 6][x0 + i] for i in range(7))
        assert all(m[y0 + 2][x0 + i] for i in range(2, 5))
    assert len(qr_matrix("x" * 213)) == 57                             # version 10, the largest here
    with pytest.raises(ValueError):
        qr_matrix("x" * 214)


def test_qr_svg_is_black_on_white():
    svg = qr_svg("hello", title='a "quoted" <title>')
    assert svg.startswith("<svg") and 'fill="#fff"' in svg and 'fill="#000"' in svg
    assert "&quot;quoted&quot; &lt;title&gt;" in svg and "<title>" not in svg


def test_qr_decodes():
    zxing = pytest.importorskip("zxingcpp")
    np = pytest.importorskip("numpy")
    for text in ["hi", "https://mm-macbook-pro.tail1a2b3c.ts.net/?k=1LOQJd1O-NeEUMBAGnjKkA-b", "y" * 180]:
        m = np.pad(np.array(qr_matrix(text), dtype=np.uint8), 4)
        img = np.where(np.kron(m, np.ones((6, 6), dtype=np.uint8)) == 1, 0, 255).astype(np.uint8)
        assert zxing.read_barcodes(img)[0].text == text


# --- the Mac page's phone link ---------------------------------------------------------------
@pytest.fixture
def mac(tmp_path, monkeypatch):
    server = UIServer(port=0).start()
    server.phone = PhoneServer(Worker(), access=AccessKey(tmp_path / "key"), port=0).start()
    calls = {"address": "https://mm-mac.tail1234.ts.net", "funnel": True}
    monkeypatch.setattr(tailscale, "funnel_address", lambda: calls["address"])
    monkeypatch.setattr(tailscale, "funnel_on", lambda port: calls["funnel"])

    def call(method, path, headers=None):
        req = urllib.request.Request(server.url + path, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    yield server, call, calls
    server.phone.stop()
    server.stop()


def test_phone_link_with_qr(mac):
    server, call, calls = mac
    code, r = call("GET", "/api/phone-link")
    secret = server.phone.access.secret
    assert code == 200 and r["on"] and r["link"] == f"https://mm-mac.tail1234.ts.net/?k={secret}"
    assert r["qr"].startswith("<svg") and "note" not in r and r["funnel"] is True
    assert r["local"].endswith(f"/?k={secret}")


def test_phone_link_says_what_is_missing(mac):
    server, call, calls = mac
    calls["funnel"] = False
    code, r = call("GET", "/api/phone-link?fresh=1")
    assert "Funnel is off" in r["note"] and "tailscale funnel --bg --https=443" in r["note"] and r["qr"]
    calls["address"] = None
    code, r = call("GET", "/api/phone-link?fresh=1")
    assert "Tailscale isn't running" in r["note"] and "qr" not in r and "link" not in r


def test_new_phone_link_needs_the_page_header(mac):
    server, call, calls = mac
    old = server.phone.access.secret
    assert call("POST", "/api/phone-link/new")[0] == 403
    assert server.phone.access.secret == old
    code, r = call("POST", "/api/phone-link/new", {"X-HomeLLaMA": "1"})
    assert code == 200 and server.phone.access.secret != old and r["link"].endswith(server.phone.access.secret)


def test_no_phone_page_no_link():
    server = UIServer(port=0).start()
    try:
        with urllib.request.urlopen(server.url + "/api/phone-link") as r:
            assert json.loads(r.read()) == {"on": False}
    finally:
        server.stop()


# --- "Add voice from a phone" on the Mac page ---------------------------------------------------
def test_mac_page_lets_a_set_up_person_add_phone_samples(mac, tmp_path):
    import time
    from types import SimpleNamespace
    from homellama.preferences import PreferenceStore
    server, call, calls = mac
    prefs = PreferenceStore(tmp_path / "profiles")
    prefs.create("MM")
    server.service = SimpleNamespace(app=SimpleNamespace(prefs=prefs), voice=None)
    server.phone.hub = SimpleNamespace(allow_file=tmp_path / "allow.json")

    def allow(user, headers={"X-HomeLLaMA": "1", "Content-Type": "application/json"}):
        req = urllib.request.Request(server.url + "/api/phone-voice/allow", method="POST", headers=headers,
                                     data=json.dumps({"user": user}).encode())
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    assert allow("MM", headers={"Content-Type": "application/json"})[0] == 403
    assert allow("nobody")[0] == 400 and allow("guest")[0] == 400
    assert not (tmp_path / "allow.json").exists()
    code, r = allow("MM")
    assert code == 200 and r["minutes"] == 10 and "New person" in r["message"] and "stay" in r["message"]
    data = json.loads((tmp_path / "allow.json").read_text())
    assert data["name"] == "MM" and 590 < data["until"] - time.time() <= 600
    assert (tmp_path / "allow.json").stat().st_mode & 0o777 == 0o600
