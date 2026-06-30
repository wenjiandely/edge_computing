from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
PROFILE_PATH = ROOT / "profiles" / "ppe.hybrid.yaml"
CLOUD_LOG = ROOT / "cloud_server.log"
CLOUD_ERR_LOG = ROOT / "cloud_server.err.log"

PI_HOST = "192.168.123.134"
PI_USER = "wenjian"
PI_PASSWORD = "849602"
PI_PROJECT_ROOT = "/home/wenjian/edge_computing"
PI_STREAM_URL = f"http://{PI_HOST}:8081/"
PI_STATUS_URL = f"http://{PI_HOST}:8081/status"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start local cloud + Raspberry Pi edge demo and open the stream page.")
    parser.add_argument("--profile", default=str(PROFILE_PATH), help="Path to the hybrid profile file.")
    parser.add_argument("--open-browser", action="store_true", help="Force-open the demo page in the default browser.")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the demo page automatically.")
    return parser.parse_args()


def read_profile(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load the profile.") from exc

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_profile(path: Path, payload: dict) -> None:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to update the profile.") from exc

    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def probe_url(url: str, timeout: float = 3.0) -> str | None:
    try:
        with urlopen(url, timeout=timeout) as response:
            body = response.read().decode("utf-8", "ignore")
            return body
    except Exception:
        return None


def get_candidate_ipv4_addresses() -> list[str]:
    candidates: list[str] = []
    try:
        hostname = socket.gethostname()
        for item in socket.getaddrinfo(hostname, None, family=socket.AF_INET):
            address = item[4][0]
            if address.startswith("192.168.") and address not in candidates:
                candidates.append(address)
    except socket.gaierror:
        pass

    env_ip = os.environ.get("EDGE_CLOUD_IP")
    if env_ip and env_ip not in candidates:
        candidates.insert(0, env_ip)
    return candidates


def stop_existing_cloud_processes() -> None:
    command = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.CommandLine -match 'cloud\\\\server.py --profile profiles\\\\ppe.hybrid.yaml' } | "
        "ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def start_local_cloud_service() -> int:
    stop_existing_cloud_processes()
    python_exe = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python_exe.exists():
        raise FileNotFoundError(f"Missing virtualenv interpreter: {python_exe}")

    stdout_handle = CLOUD_LOG.open("ab")
    stderr_handle = CLOUD_ERR_LOG.open("ab")
    creationflags = 0x00000008 | 0x00000200
    proc = subprocess.Popen(
        [str(python_exe), "cloud\\server.py", "--profile", "profiles\\ppe.hybrid.yaml"],
        cwd=ROOT,
        stdout=stdout_handle,
        stderr=stderr_handle,
        creationflags=creationflags,
    )
    return proc.pid


def wait_for_url(url: str, timeout: float, label: str) -> str:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        body = probe_url(url, timeout=3.0)
        if body is not None:
            return body
        last_error = f"{label} not ready yet"
        time.sleep(1.0)
    raise TimeoutError(last_error or f"Timed out waiting for {label}")


def ensure_profile_cloud_ip(profile_path: Path, ip_address: str) -> None:
    payload = read_profile(profile_path)
    network = payload.setdefault("network", {})
    network["cloud_base_url"] = f"http://{ip_address}:8000"
    write_profile(profile_path, payload)


def connect_ssh():
    try:
        import paramiko
    except ImportError as exc:
        raise RuntimeError("paramiko is required to control the Raspberry Pi over SSH.") from exc

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(hostname=PI_HOST, username=PI_USER, password=PI_PASSWORD, timeout=15)
    return client


def remote_exec(client, command: str, timeout: float = 20.0) -> tuple[str, str]:
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode("utf-8", "ignore")
    err = stderr.read().decode("utf-8", "ignore")
    return out, err


def remote_profile_allows_cloud(client) -> bool:
    command = (
        "python3 - <<'PY'\n"
        "import urllib.request\n"
        "try:\n"
        "    with urllib.request.urlopen('http://127.0.0.1:8081/status', timeout=3) as r:\n"
        "        data = r.read().decode('utf-8', 'ignore').strip() or '{}'\n"
        "        print(data)\n"
        "except Exception:\n"
        "    print('{}')\n"
        "PY"
    )
    out, _ = remote_exec(client, command, timeout=10.0)
    try:
        payload = json.loads(out.strip() or "{}")
    except json.JSONDecodeError:
        return False
    return bool(payload)


def upload_profile_and_restart_edge(client, local_profile_path: Path) -> None:
    remote_profile_path = f"{PI_PROJECT_ROOT}/profiles/ppe.hybrid.yaml"
    sftp = client.open_sftp()
    try:
        sftp.put(str(local_profile_path), remote_profile_path)
    finally:
        sftp.close()

    try:
        client.exec_command("pkill -f 'python edge/edge_app.py --profile profiles/ppe.hybrid.yaml' || true", timeout=5)
    except Exception:
        pass
    time.sleep(2)
    client.exec_command(
        f"cd {PI_PROJECT_ROOT} && nohup .venv/bin/python edge/edge_app.py --profile profiles/ppe.hybrid.yaml > edge_stream.log 2>&1 < /dev/null &",
        timeout=5,
    )


def choose_reachable_cloud_ip(profile_path: Path) -> str:
    payload = read_profile(profile_path)
    configured_url = str(payload["network"]["cloud_base_url"])
    configured_ip = configured_url.split("://", 1)[-1].split(":", 1)[0]
    candidates = [configured_ip, *get_candidate_ipv4_addresses()]
    deduped: list[str] = []
    for ip in candidates:
        if ip not in deduped:
            deduped.append(ip)

    with connect_ssh() as client:
        for ip in deduped:
            command = (
                "python3 - <<'PY'\n"
                "import urllib.request\n"
                f"url = 'http://{ip}:8000/health'\n"
                "try:\n"
                "    with urllib.request.urlopen(url, timeout=4) as r:\n"
                "        print('OK')\n"
                "except Exception as exc:\n"
                "    print(f'ERR {exc}')\n"
                "PY"
            )
            out, _ = remote_exec(client, command, timeout=10.0)
            if "OK" in out:
                return ip

    raise RuntimeError("Unable to find a laptop IP that the Raspberry Pi can reach on port 8000.")


def open_browser(url: str) -> None:
    if sys.platform.startswith("win"):
        os.startfile(url)  # type: ignore[attr-defined]
    else:
        import webbrowser

        webbrowser.open(url)


def main() -> None:
    args = parse_args()
    profile_path = Path(args.profile).resolve()

    print("Starting laptop cloud service...")
    cloud_pid = start_local_cloud_service()
    print(f"Local cloud PID: {cloud_pid}")
    wait_for_url("http://127.0.0.1:8000/health", timeout=25.0, label="local cloud health")

    print("Picking a Raspberry Pi reachable laptop IP...")
    reachable_ip = choose_reachable_cloud_ip(profile_path)
    print(f"Using cloud endpoint IP: {reachable_ip}")
    ensure_profile_cloud_ip(profile_path, reachable_ip)

    print("Restarting Raspberry Pi edge service...")
    with connect_ssh() as client:
        upload_profile_and_restart_edge(client, profile_path)

    wait_for_url(PI_STATUS_URL, timeout=40.0, label="Raspberry Pi stream status")
    print(f"Demo ready: {PI_STREAM_URL}")

    if not args.no_browser:
        if args.open_browser or os.environ.get("EDGE_DEMO_OPEN_BROWSER", "1") != "0":
            print("Opening demo page in the default browser...")
            open_browser(PI_STREAM_URL)


if __name__ == "__main__":
    main()
