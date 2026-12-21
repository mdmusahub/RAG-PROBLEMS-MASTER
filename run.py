"""Model Hub launcher. Usage: python run.py  ->  http://localhost:8080
Model folders are never modified; per-model settings live in models.json."""
import json, os, re, socket, subprocess, sys, threading, time, atexit
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).parent.resolve()
STATIC = ROOT / "hub" / "index.html"
HUB_PORT = 8080
BASE_PORT = 9001
SKIP = {"hub", "__pycache__", "node_modules", "venv", ".venv"}
procs = {}  # id -> Popen

def load_overrides():
    f = ROOT / "models.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else {}

def root_python():
    # Nested environments are retained for rollback only.
    path = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Create the root .venv with Python 3.12 and install requirements.txt.")
    return str(path)


def project_root(d):
    """Zips often nest one folder deep (demo/x/x/app.py). Descend if needed."""
    for _ in range(3):
        if any((d / f).exists() for f in ("app.py", "streamlit_app.py", "manage.py", "main.py")): return d
        subs = [s for s in d.iterdir() if s.is_dir() and s.name not in SKIP and not s.name.startswith((".", "__"))]
        if len(subs) == 1: d = subs[0]
        else: break
    return d

def detect_cmd(d):
    py = root_python()
    for name in ("app.py", "streamlit_app.py"):
        f = d / name
        if f.exists() and "gradio" in f.read_text("utf-8", "ignore") and "streamlit" not in f.read_text("utf-8", "ignore"):
            return f'"{py}" {name}'
        if f.exists() and "streamlit" in f.read_text("utf-8", "ignore"):
            return f'"{py}" -m streamlit run {name} --server.port {{port}} --server.headless true --browser.gatherUsageStats false'
    if (d / "manage.py").exists(): return f'"{py}" manage.py runserver {{port}} --noreload'
    f = d / "main.py"
    if f.exists() and "fastapi" in f.read_text("utf-8", "ignore").lower():
        return f'"{py}" -m uvicorn main:app --port {{port}}'
    return None

def scan():
    ov, out = load_overrides(), []
    dirs = sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name not in SKIP and not p.name.startswith((".", "__")))
    for i, top in enumerate(dirs):
        o = ov.get(top.name, {})
        d = project_root(top)
        readme = next((d / n for n in ("README.md", "readme.md", "README.txt") if (d / n).exists()), None)
        py = root_python()
        fix = lambda c: c.replace("{py}", f'"{py}"')
        cmd = o.get("cmd") or detect_cmd(d)
        cmd = fix(cmd) if cmd else None
        out.append(dict(
            id=top.name, title=o.get("title", top.name.replace("_", " ").replace("-", " ").title()),
            developer=o.get("developer", ""), description=o.get("description", ""),
            icon=o.get("icon", "🧠"), tags=o.get("tags", []), accent=o.get("accent", "#7c5cff"), port=o.get("port", BASE_PORT + i), cmd=cmd, cwd=str(d / o["cwd"]) if o.get("cwd") else str(d), env=o.get("env", {}),
            services=[{**s, "cmd": fix(s["cmd"])} for s in o.get("services", [])],
            about=readme.read_text("utf-8", "ignore")[:6000] if readme else "",
        ))
    return out

def up(port):
    with socket.socket() as s:
        s.settimeout(0.3); return s.connect_ex(("127.0.0.1", port)) == 0

launch_lock = threading.RLock()
phases = {}
START_TIMEOUT = 180


def state(m):
    with launch_lock:
        key = m["id"]
        if key in phases:
            phase = phases[key]
            return {"status": "starting" if phase else "failed", "phase": phase}
        p = procs.get(key)
        if p and p.poll() is not None:
            procs.pop(key)
        if up(m["port"]):
            return {"status": "running"}
        return {"status": "stopped" if m["cmd"] else "unconfigured"}


def spawn(key, cmd, cwd, port, env):
    procs[key] = subprocess.Popen(cmd.format(port=port), shell=True, cwd=cwd,
        env={**os.environ, "GRADIO_SERVER_PORT": str(port), "GRADIO_SERVER_NAME": "127.0.0.1", **env},
        stdout=open(ROOT / "hub" / f'{key.replace(":", "_")}.log', "w"), stderr=subprocess.STDOUT)

MODEL_PROJECTS = {"neurolens_ai", "PROBLEM IMPLEMENTATION (RAG)", "rag-research",
                  "Vector_Search_Crowding_Demo_Qwen"}
model_lock = threading.Lock()
model_process = None
model_launch = None


def stop_models():
    if model_process and model_process.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(model_process.pid)],
                           capture_output=True)
        else:
            model_process.terminate()
        model_process.wait(timeout=10)


atexit.register(stop_models)


def ensure_models():
    global model_process, model_launch
    from http.client import HTTPConnection, HTTPException
    port = int(os.getenv("HUB_MODEL_PORT", "8020"))
    with model_lock:
        if model_process is None or model_process.poll() is not None:
            if up(port):
                raise RuntimeError(f"Model service port {port} already occupied")
            model_launch = os.urandom(16).hex()
            model_process = subprocess.Popen(
                [root_python(), str(ROOT / "hub" / "model_service.py")], cwd=ROOT,
                env={**os.environ, "HUB_MODEL_LAUNCH": model_launch})
        for _ in range(300):
            if model_process.poll() is not None:
                break
            conn = HTTPConnection("127.0.0.1", port, timeout=1)
            try:
                conn.request("GET", "/health")
                if json.loads(conn.getresponse().read()).get("launch") == model_launch:
                    return
            except (OSError, HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(.1)
        raise RuntimeError("Local model service did not start")


def wait_ready(key, port, path, deadline):
    from http.client import HTTPConnection, HTTPException
    while time.monotonic() < deadline:
        process = procs.get(key)
        if process and process.poll() is not None:
            raise RuntimeError(f"{key} exited during startup")
        conn = HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            if response.status == 200:
                if path == "/":
                    return
                data = json.loads(response.read())
                if isinstance(data, dict) and ("retrieval" in data or data.get("status") == "ok"):
                    return
        except (OSError, HTTPException, ValueError):
            pass
        finally:
            conn.close()
        time.sleep(.5)
    raise TimeoutError(f"{key} not ready on port {port}")


def launch(m):
    key = m["id"]
    # Vector startup fits UMAP and HDBSCAN before its health endpoint opens.
    timeout = 480 if key == "Vector_Search_Crowding_Demo_Qwen" else START_TIMEOUT
    deadline = time.monotonic() + timeout
    try:
        for i, service in enumerate(m["services"]):
            name = f"{key}:{i}"
            port = service["port"]
            cwd = str(Path(m["cwd"]) / service.get("cwd", ""))
            if not up(port):
                spawn(name, service["cmd"], cwd, port, m["env"])
            wait_ready(name, port, "/health", deadline)
        if key in MODEL_PROJECTS:
            with launch_lock:
                phases[key] = "Checking model service…"
            ensure_models()
        with launch_lock:
            phases[key] = "Preparing research environment…"
        if not up(m["port"]):
            spawn(key, m["cmd"], m["cwd"], m["port"], m["env"])
        wait_ready(key, m["port"], "/", deadline)
    except Exception:
        import traceback
        traceback.print_exc()
        with launch_lock:
            stop(m)
            phases[key] = None
    else:
        with launch_lock:
            phases.pop(key, None)


def start(m):
    with launch_lock:
        current = state(m)["status"]
        if current not in ("stopped", "failed"):
            return current
        phases[m["id"]] = "Starting backend…" if m["services"] else "Preparing research environment…"
        threading.Thread(target=launch, args=(m,), daemon=True).start()
        return "starting"


def stop(m):
    for k in [k for k in procs if k == m["id"] or k.startswith(m["id"] + ":")]:
        p = procs.pop(k)
        if os.name == "nt": subprocess.run(f"taskkill /F /T /PID {p.pid}", shell=True, capture_output=True)
        else: p.terminate()

atexit.register(lambda: [stop(m) for m in scan()])

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            self.send_response(code); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(b)
        except (ConnectionError, TimeoutError): pass  # browser closed/refreshed mid-response
    def do_GET(self):
        if self.path == "/api/models":
            return self.send(200, [{**{k: v for k, v in m.items() if k not in ("cmd", "cwd", "env", "services")}, **state(m)} for m in scan()])
        self.send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
    def do_POST(self):
        m = re.match(r"/api/models/([^/]+)/(start|stop)$", unquote(self.path))
        mod = next((x for x in scan() if m and x["id"] == m.group(1)), None)
        if not mod: return self.send(404, {"error": "not found"})
        if m.group(2) == "start": return self.send(200, {"status": start(mod)})
        with launch_lock:
            if phases.get(mod["id"]):
                return self.send(409, {"status": "starting"})
            stop(mod)
            phases.pop(mod["id"], None)
        self.send(200, {"status": "stopped"})

if __name__ == "__main__":
    if Path(sys.prefix).absolute() != ROOT / ".venv":
        raise SystemExit(subprocess.call([root_python(), str(ROOT / "run.py"), *sys.argv[1:]]))
    print(f"Model Hub -> http://localhost:{HUB_PORT}")
    ThreadingHTTPServer(("127.0.0.1", HUB_PORT), H).serve_forever()