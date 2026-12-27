"""Build the static viewer. Validation images are served only by the optional local checker."""
import argparse
import hashlib
import json
import mimetypes
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from src.paths import ROOT

UI = ROOT / "src/web/ui"
WEB = ROOT / "src/web/browser"
ORT = WEB / "node_modules/onnxruntime-web"
SITE = ROOT / "runs/e11d/site"
MODEL = "e1_beta.onnx"
MODEL_HASH = "308a7d591c636132fe0c6172f847b86297aa316f06c595ac2894e8d63cdcedea"
INPUT_HASH = "67e7c3641fc7467f057baa5e89d0f5fc718033e931338020c4497a9f98a6a157"
RESULT_HASH = "ec9b16dbe36d9dc09ad65552e7a64c670f93f9bd4b3dd7eb909806b1b4798528"
RUNTIME = ("ort.min.mjs", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm")
HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=()",
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; "
                               "worker-src 'self'; media-src 'self' blob:; img-src 'self' blob:; "
                               "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
}


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Wrong E11c file: {path}")


def viewer():
    html = (UI / "index.html").read_text(encoding="utf-8")
    html = "\n".join(line for line in html.splitlines() if 'data-mode="rtsp"' not in line)
    html = html.replace('<body>', '<body data-device="browser">')
    html = html.replace('<script src="/app.js"', '<script src="/client.js" defer></script>\n'
                        '  <script src="/e13.js" defer></script>\n  <script src="/app.js"')
    html = html.replace("E11b", "E14").replace("Đang chuẩn bị ảnh mẫu…", "Đang mở ứng dụng…")
    html = html.replace(" Chọn OpenCV trước khi mở tệp để xét lần lượt từng giây.", "")
    html = html.replace("Máy chủ chỉ dùng nguồn RTSP do người chạy cấu hình. Hướng dẫn cài đặt nằm trong docs/deployment/local.md.",
                        "Mô hình chạy ngay trong trình duyệt. Lần đầu cần tải khoảng 34 MiB. "
                        "Telegram chỉ nhận thông tin khi người vận hành bật gửi thật. "
                        "Gửi ảnh cần bật riêng. Đóng trang sẽ dừng phân tích.")
    html = html.replace('<div id="stage">', '<div id="stage"><div class="forest" aria-hidden="true"></div>')
    return html.encode()


def build(inputs, site=SITE):
    checked(inputs, INPUT_HASH)
    if not (ORT / "package.json").is_file():
        raise ValueError("Run npm ci --prefix src/web/browser --ignore-scripts first.")
    if json.loads((ORT / "package.json").read_text(encoding="utf-8"))["version"] != "1.23.2":
        raise ValueError("Expected onnxruntime-web 1.23.2")
    with zipfile.ZipFile(inputs) as z:
        model = z.read(MODEL)
        if hashlib.sha256(model).hexdigest() != MODEL_HASH:
            raise ValueError("Wrong E11c model")
        config = {key: json.loads(z.read(key + ".json")) for key in ("e8", "e7b")}
    config["sha256"] = MODEL_HASH
    files = {MODEL: model, "config.json": json.dumps(config).encode(), "index.html": viewer(),
             "_headers": ("/*\n" + "".join(f"  {k}: {v}\n" for k, v in HEADERS.items())).encode()}
    for folder, names in ((UI, ("app.js", "temporal.js", "style.css", "events.js", "events.css")),
                          (WEB, ("detector.mjs", "runtime.mjs", "worker.mjs", "client.js", "e13.js", "forest.svg", "NOTICE.txt")),
                          (ORT / "dist", RUNTIME)):
        files.update({name: (folder / name).read_bytes() for name in names})
    files["style.css"] += b"\n" + (WEB / "browser.css").read_bytes()
    site.mkdir(parents=True, exist_ok=True)
    if any(p.name not in files or p.is_symlink() or not p.is_file() for p in site.iterdir()):
        raise ValueError(f"Unexpected files in {site}. Use a clean site directory.")
    for name, content in files.items():
        if len(content) > 25 * 1024**2:
            raise ValueError(f"Asset exceeds 25 MiB: {name}")
        (site / name).write_bytes(content)
    print(f"Built {len(files)} files in {site}", flush=True)
    return files


def add_validation(files, inputs, results):
    checked(results, RESULT_HASH)
    with zipfile.ZipFile(results) as z:
        rows = json.loads(z.read("comparisons.json"))
        limits = json.loads(z.read("metrics.json"))["limits"]
    expected = [{"image": row["image"], "reason": row["reason"], "pt": row["pt"]} for row in rows]
    files["expected.json"] = json.dumps({"rows": expected, "limits": limits}).encode()
    demos = [r["image"] for r in expected if r["reason"] == "demo"]
    files["client.js"] = ("window.browserSamples=" + json.dumps(demos) + ";\n").encode() + files["client.js"]
    for name in ("verify.html", "verify.mjs", "compare.mjs"):
        files[name] = (WEB / name).read_bytes()
    with zipfile.ZipFile(inputs) as z:
        for row in expected:
            name = row["image"]
            files["samples/" + name] = z.read("images/" + name)


def serve(files, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return self.send_error(403)
            name = unquote(urlsplit(self.path).path)[1:] or "index.html"
            if name not in files or name == "_headers":
                return self.send_error(404)
            mime = {".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm"}
            self.send_response(200)
            self.send_header("Content-Type", mime.get(Path(name).suffix) or mimetypes.guess_type(name)[0]
                             or "application/octet-stream")
            self.send_header("Content-Length", str(len(files[name])))
            self.send_header("Cache-Control", "no-store")
            for key, value in HEADERS.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(files[name])

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"http://127.0.0.1:{port}/", flush=True)
        if "verify.html" in files:
            print(f"http://127.0.0.1:{port}/verify.html", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    inputs = ROOT / "runs/e11c/E11c_inputs.zip"
    parser.add_argument("--inputs", type=Path, default=inputs if inputs.is_file() else ROOT / inputs.name)
    parser.add_argument("--results", type=Path, default=ROOT / "runs/e11c/E11c_results.zip")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Serve the private validation page on localhost")
    mode.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    try:
        assets = build(args.inputs)
        if args.verify:
            add_validation(assets, args.inputs, args.results)
        if not args.build_only:
            serve(assets, args.port)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
