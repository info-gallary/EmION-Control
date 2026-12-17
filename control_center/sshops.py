"""SSH operations against Raspberry Pi 5 nodes (paramiko).

Used for: connectivity test, agent deployment (SFTP), starting/stopping the
agent, arbitrary remote commands ("modify them") and reboots. Model updates
do NOT go over SSH — agents download and verify them over HTTP themselves
(Algorithm XIV step 12).
"""

from __future__ import annotations

import io
import json
import socket

try:
    import paramiko
except ImportError:  # sim-only installs can run without paramiko
    paramiko = None

from .paths import agent_source, MODELS_DIR

AGENT_SRC = agent_source()
# Demo layout: every Pi keeps its agent in ~/Downloads/EmION/<node_id>
# (S1, S2, ...), mirroring the laptop's Downloads/EmION/GS.
REMOTE_BASE = "Downloads/EmION"
REPLAY_SRC = MODELS_DIR / "emad_replay.npz"   # real ESA telemetry for EmAD replay
# "[a]gent.py" so pkill/pgrep never match the remote shell running the command
AGENT_PATTERN = "Downloads/EmION/[^ ]*/[a]gent.py"


def remote_dir_for(home: str, node_id: str) -> str:
    return f"{home}/{REMOTE_BASE}/{node_id}"

# uploaded next to agent.py so boot-persistence is one command on the Pi:
#   sudo cp ~/emion_agent/emion-agent.service /etc/systemd/system/ \
#     && sudo systemctl daemon-reload && sudo systemctl enable --now emion-agent
SERVICE_TEMPLATE = """[Unit]
Description=EmION-RPi swarm node agent (Algorithm XIV)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User={user}
WorkingDirectory={remote_dir}
ExecStart={remote_dir}/.venv/bin/python {remote_dir}/agent.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
"""

SSH_TIMEOUT = 8


class SSHError(RuntimeError):
    pass


def _client(host: str, user: str, port: int, password: str | None = None,
            key_path: str | None = None) -> "paramiko.SSHClient":
    if paramiko is None:
        raise SSHError("paramiko is not installed (pip install paramiko)")
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs = dict(hostname=host, username=user, port=port, timeout=SSH_TIMEOUT,
                  allow_agent=True, look_for_keys=True)
    if password:
        kwargs.update(password=password, look_for_keys=False, allow_agent=False)
    if key_path:
        kwargs.update(key_filename=key_path)
    try:
        cli.connect(**kwargs)
    except (paramiko.AuthenticationException, paramiko.SSHException,
            socket.error, OSError) as e:
        raise SSHError(f"SSH connect to {user}@{host}:{port} failed: {e}") from e
    return cli


def run_command(host: str, user: str, port: int, command: str,
                password: str | None = None, timeout: int = 30) -> dict:
    cli = _client(host, user, port, password)
    try:
        _, stdout, stderr = cli.exec_command(command, timeout=timeout)
        out = stdout.read().decode(errors="replace")
        err = stderr.read().decode(errors="replace")
        code = stdout.channel.recv_exit_status()
        return {"exit_code": code, "stdout": out[-8000:], "stderr": err[-4000:]}
    finally:
        cli.close()


def test_connection(host: str, user: str, port: int, password: str | None = None) -> dict:
    res = run_command(host, user, port,
                      "uname -a && python3 --version && cat /proc/device-tree/model 2>/dev/null; echo",
                      password)
    return {"ok": res["exit_code"] == 0, "info": (res["stdout"] + res["stderr"]).strip()}


def deploy_agent(host: str, user: str, port: int, config: dict,
                 password: str | None = None) -> dict:
    """Upload agent.py + config.json (+ ESA replay data) and (re)start the agent.

    Creates a venv with onnxruntime + numpy on first deploy (needs internet on
    the Pi, e.g. through the laptop hotspot) so EmAD runs as real ONNX
    inference. If that fails the agent still runs on stdlib python3 with the
    heuristic scorer.
    """
    cli = _client(host, user, port, password)
    try:
        _, stdout, _ = cli.exec_command("echo $HOME")
        home = stdout.read().decode().strip() or f"/home/{user}"
        remote_dir = remote_dir_for(home, config["node_id"])
        _, stdout, _ = cli.exec_command(f"mkdir -p {remote_dir}/models && echo ok")
        stdout.read()

        sftp = cli.open_sftp()
        sftp.put(str(AGENT_SRC), f"{remote_dir}/agent.py")
        sftp.putfo(io.BytesIO(json.dumps(config, indent=2).encode()),
                   f"{remote_dir}/config.json")
        sftp.putfo(io.BytesIO(SERVICE_TEMPLATE.format(
            user=user, remote_dir=remote_dir).encode()),
            f"{remote_dir}/emion-agent.service")
        replay = "no replay file on GS"
        if REPLAY_SRC.exists():
            sftp.put(str(REPLAY_SRC), f"{remote_dir}/emad_replay.npz")
            replay = "ESA replay uploaded"
        try:  # the active EmAD model, so a new satellite starts with real inference
            from . import models_registry
            active = models_registry.list_models().get("active")
            src = models_registry.file_path(active) if active else None
            if src and src.exists():
                sftp.put(str(src), f"{remote_dir}/models/active.onnx")
                sftp.putfo(io.BytesIO(json.dumps({"version": active}).encode()),
                           f"{remote_dir}/models/active_meta.json")
                replay += f" · model {active}"
        except Exception:  # noqa: BLE001
            pass
        sftp.close()

        venv_cmd = (
            f"cd {remote_dir} && if ! .venv/bin/python -c 'import onnxruntime, numpy' "
            f"2>/dev/null; then python3 -m venv --system-site-packages .venv && "
            f".venv/bin/pip install -q onnxruntime numpy && echo VENV_READY "
            f"|| echo VENV_FAILED; else echo VENV_OK; fi")
        _, stdout, stderr = cli.exec_command(venv_cmd, timeout=900)
        venv_out = (stdout.read().decode() + stderr.read().decode()).strip()
        py = ".venv/bin/python" if ("VENV_OK" in venv_out or "VENV_READY" in venv_out) \
            else "python3"

        # autostart at boot (user crontab: no sudo needed)
        py_abs = f"{remote_dir}/.venv/bin/python" if py != "python3" else "/usr/bin/python3"
        cron_line = (f"@reboot sleep 20 && cd {remote_dir} && {py_abs} {remote_dir}/agent.py "
                     f">> {remote_dir}/agent.log 2>&1")
        cron_cmd = (f"(crontab -l 2>/dev/null | grep -v 'EmION/.*/agent.py'; "
                    f"echo '{cron_line}') | crontab -")
        _, stdout, _ = cli.exec_command(cron_cmd, timeout=15)
        stdout.read()

        # restart agent detached; log to agent.log
        # not pkill: this command line itself contains ".../agent.py", so pkill -f would
        # match and kill the very shell that is about to start the agent
        cmd = (f"for p in $(pgrep -f '{AGENT_PATTERN}'); do [ \"$p\" != \"$$\" ] && kill \"$p\"; done "
               f"2>/dev/null; sleep 1; cd {remote_dir} && "
               f"(nohup {py} {remote_dir}/agent.py > agent.log 2>&1 < /dev/null &) ; "
               f"sleep 3 && pgrep -f '{remote_dir}/[a]gent.py' >/dev/null "
               f"&& echo STARTED || (echo FAILED; tail -n 20 agent.log)")
        _, stdout, stderr = cli.exec_command(cmd, timeout=30)
        out = stdout.read().decode() + stderr.read().decode()
        started = "STARTED" in out
        venv_note = venv_out.splitlines()[-1] if venv_out else ""
        return {"ok": started,
                "detail": f"{out.strip()} · {remote_dir} · {replay} · {venv_note}",
                "remote_dir": remote_dir}
    finally:
        cli.close()


def stop_agent(host: str, user: str, port: int, password: str | None = None) -> dict:
    res = run_command(host, user, port,
                      f"pkill -f '{AGENT_PATTERN}' && echo STOPPED || echo NOT_RUNNING",
                      password)
    return {"ok": True, "detail": res["stdout"].strip()}


def fetch_agent_log(host: str, user: str, port: int, password: str | None = None,
                    lines: int = 100) -> str:
    res = run_command(host, user, port,
                      f"tail -n {lines} ~/{REMOTE_BASE}/*/agent.log 2>/dev/null",
                      password)
    return res["stdout"]


def reboot(host: str, user: str, port: int, password: str | None = None) -> dict:
    res = run_command(host, user, port, "sudo -n reboot || sudo reboot", password, timeout=10)
    return {"ok": res["exit_code"] == 0 or "closed" in res["stderr"].lower(),
            "detail": (res["stdout"] + res["stderr"]).strip()}
