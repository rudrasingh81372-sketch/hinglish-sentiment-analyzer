"""Local interactive demo. Run sentiment.py train first."""
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import joblib
from sentiment import ROOT, normalize


def render_page(text="", prediction=None, error=None):
    result = (f'<div class="prediction"><small>MODEL PREDICTION</small><strong>{escape(prediction)}</strong></div>'
              if prediction else "")
    if error:
        result = f'<p class="error">{escape(error)}</p>'
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hinglish Sentiment Lab</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f3;color:#1b3530;font:16px system-ui,sans-serif}}
main{{max-width:760px;margin:0 auto;padding:50px 20px}}
.eyebrow{{font-weight:700;font-size:12px;letter-spacing:.15em;color:#327b6e}}
h1{{font-size:clamp(32px,6vw,52px);line-height:1.04;letter-spacing:-.04em;margin:12px 0}}
.lead{{max-width:60ch;color:#50635d;line-height:1.6}}
.panel{{background:white;border:1px solid #d7e3df;border-radius:18px;padding:24px;margin:24px 0}}
label{{font-weight:650}}textarea{{display:block;width:100%;font:inherit;border:1px solid #aabeb8;border-radius:9px;margin:10px 0 16px;padding:14px;resize:vertical}}
button{{cursor:pointer;background:#155f51;color:white;border:none;border-radius:9px;padding:12px 18px;font:inherit;font-weight:650}}
.prediction{{background:#e5f2eb;border:1px solid #b6dbcc;border-radius:10px;margin:18px 0 0;padding:16px}}
.prediction strong{{display:block;font-size:32px;text-transform:capitalize}}small{{font-size:12px;letter-spacing:.1em;color:#526b64}}
.error{{color:#a64b30}}aside{{color:#50635d;line-height:1.6;font-size:14px}}
code{{font-size:14px}}
</style><main><div class="eyebrow">NLP EXPERIMENT / CODE-MIXED TEXT</div>
<h1>What mood is this Hinglish text?</h1><p class="lead">A locally trained word n-gram model classifies text as positive, neutral or negative. Try a phrase with Hindi and English mixed together.</p>
<section class="panel"><form method="post"><label for="message">Your text</label><textarea id="message" name="text" rows="3" maxlength="500" required placeholder="bahut badhiya yaar congratulations">{escape(text)}</textarea><button type="submit">Analyze sentiment</button></form>{result}</section>
<aside>Try <code>bhai itna ghatiya service kyu hai</code> or <code>kal meeting 10 baje hai</code>. The selected model achieved 64.2% macro F1 on its held-out social-media test set. New kinds of messages, sarcasm and negation may be misclassified. This local demo is not a production moderation tool.</aside></main></html>"""


class Handler(BaseHTTPRequestHandler):
    model = None

    def send_page(self, page, status=200):
        body = page.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.send_page(render_page())

    def do_POST(self):
        if self.path != "/":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 10000:
            self.send_page(render_page(error="Enter up to 500 characters."), 400)
            return
        form = parse_qs(self.rfile.read(length).decode("utf-8", "replace"))
        text = form.get("text", [""])[0]
        if not text.strip() or len(text) > 500:
            self.send_page(render_page(text[:500], error="Enter up to 500 characters."), 400)
            return
        prediction = str(self.model.predict([normalize(text)])[0])
        self.send_page(render_page(text, prediction))


if __name__ == "__main__":
    if not (ROOT / "model.joblib").is_file():
        raise SystemExit("Run python sentiment.py download and python sentiment.py train first.")
    Handler.model = joblib.load(ROOT / "model.joblib")
    print("Demo: http://127.0.0.1:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
