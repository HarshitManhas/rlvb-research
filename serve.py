"""Serve the demo and build a source ZIP from an explicit allowlist on demand."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent


def archive():
    buf = BytesIO()
    patterns = ("README.md", "requirements.txt", "serve.py", "rlvb/*.py",
                "tests/*.py", "demo/template.html", "demo/colab.html", "runs/index.html",
                "runs/*.npz", "runs/*.json", "requirements-study.txt", "RESEARCH.md",
                "RLVB_GPU.ipynb", "study/*.py", "study/*.html", "study_results/*.csv",
                "study_results/*.pt", "study_results/*.json", "study_results/index.html", "gpu_results/*.csv", "gpu_results/*.json",
                "gpu_results/*.pt", "gpu_results/*.pdf", "gpu_results/*.html",
                "gpu_results/figures/*.png", "gpu_results/figures/*.pdf", "GPU_RESULTS.md")
    with ZipFile(buf, "w", ZIP_DEFLATED) as z:
        for pattern in patterns:
            for path in sorted(ROOT.glob(pattern)):
                if path.is_file() and not path.is_symlink():
                    z.write(path, "RLVB-Research/" + path.relative_to(ROOT).as_posix())
    return buf.getvalue()


class Demo(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        route = self.path.split("?")[0]
        if route in ("/", "/index.html"):
            body = (ROOT / "runs/index.html").read_bytes()
            content = "text/html; charset=utf-8"
        elif route in ("/gpu", "/gpu/", "/gpu/play", "/gpu/report.pdf", "/gpu/present"):
            file = {"/gpu/play":"play.html", "/gpu/report.pdf":"report.pdf",
                    "/gpu/present":"present.html"}.get(route,"index.html")
            body = (ROOT / "gpu_results" / file).read_bytes()
            content = "application/pdf" if file.endswith(".pdf") else "text/html; charset=utf-8"
        elif route == "/study":
            body = (ROOT / "study_results/index.html").read_bytes()
            content = "text/html; charset=utf-8"
        elif route == "/colab":
            payload = base64.b64encode((ROOT / "RLVB_GPU.ipynb").read_bytes())
            body = (ROOT / "demo/colab.html").read_bytes().replace(b"NOTEBOOK_BASE64", payload)
            content = "text/html; charset=utf-8"
        elif route == "/RLVB_GPU.ipynb":
            body = (ROOT / "RLVB_GPU.ipynb").read_bytes()
            content = "application/octet-stream"
        elif route == "/project.zip":
            body = archive()
            content = "application/zip"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        if route == "/project.zip":
            self.send_header("Content-Disposition", 'attachment; filename="RLVB-Research.zip"')
        if route == "/RLVB_GPU.ipynb":
            self.send_header("Content-Disposition", 'attachment; filename="RLVB_GPU.ipynb"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    ThreadingHTTPServer((args.host, args.port), Demo).serve_forever()
