"""The explorer's one write path: POST /api/label must authenticate, accept only keys and values the server enumerated
at startup, persist atomically, and be absent entirely when the server runs read-only."""
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _load():
    spec = importlib.util.spec_from_file_location("gop_explorer", REPO / "explorer" / "gop_explorer.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gop_explorer"] = mod
    spec.loader.exec_module(mod)
    return mod


gx = _load()
KEY = "homograph|zonos2|clean|homograph_en_0083"


class LabelEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gop_labels_"))
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), gx.ExplorerHandler)
        self.srv.page_body = b"<html></html>"
        self.srv.data_body = b"{}"
        self.srv.audio_files = {}
        self.srv.label_keys = {KEY: ("lead_nou", "lead_nou-vrb", "unclear"), "phone|inj_0001_af_heart_c": gx.PHONE_VALUES}
        self.srv.labels = gx.LabelStore(self.tmp / "labels.json")
        self.srv.token = "s3cret"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def post(self, body, token="s3cret", raw=None):
        req = urllib.request.Request(self.base + "/api/label", data=raw if raw is not None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Label-Token": token}, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def stored(self):
        return gx.LabelStore(self.tmp / "labels.json").read()

    def test_rejects_wrong_token_unknown_key_and_illegal_value_without_writing(self):
        self.assertEqual(self.post({"key": KEY, "said": "unclear"}, token="nope"), 403)
        self.assertEqual(self.post({"key": "names|x|clean|y", "said": "correct"}), 400)
        self.assertEqual(self.post({"key": "../../etc/passwd", "said": "unclear"}), 400)
        self.assertEqual(self.post({"key": KEY, "said": "lead_vrb"}), 400)       # a sense of another word
        self.assertEqual(self.post({"key": "phone|inj_0001_af_heart_c", "said": "lead_nou"}), 400)
        self.assertEqual(self.post(None, raw=b"x" * 5000), 400)                   # over the body cap
        self.assertEqual(self.post(None, raw=b"not json"), 400)
        self.assertEqual(self.stored(), {})
        self.assertFalse((self.tmp / "labels.json").exists())

    def test_label_round_trip_overwrite_and_clear(self):
        self.assertEqual(self.post({"key": KEY, "said": "lead_nou-vrb"}), 200)
        self.assertEqual(self.stored()[KEY]["said"], "lead_nou-vrb")
        self.assertEqual(self.post({"key": KEY, "said": "lead_nou"}), 200)       # overwrite
        self.assertEqual(self.stored()[KEY]["said"], "lead_nou")
        with urllib.request.urlopen(self.base + "/api/labels") as r:
            self.assertEqual(json.loads(r.read())[KEY]["said"], "lead_nou")
        self.assertEqual(self.post({"key": KEY, "said": None}), 200)             # null clears
        self.assertEqual(self.stored(), {})
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["labels.json"])   # no temp files left behind

    def test_read_only_server_has_no_write_route(self):
        self.srv.token = None
        self.assertEqual(self.post({"key": KEY, "said": "unclear"}), 404)
        self.assertEqual(self.stored(), {})


if __name__ == "__main__":
    unittest.main()
