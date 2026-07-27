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

from .paths import agent_source

AGENT_SRC = agent_source()
REMOTE_DIR = "~/emion_agent"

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
ExecStart=/usr/bin/python3 {remote_dir}/agent.py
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
    """Upload agent.py + per-node config.json and (re)start the agent.

    The agent is pure Python 3 stdlib, so no pip install is needed on the Pi.
    """
    cli = _client(host, user, port, password)
    try:
        # resolve home dir for sftp paths
        _, stdout, _ = cli.exec_command("echo $HOME")
        home = stdout.read().decode().strip() or f"/home/{user}"
        remote_dir = f"{home}/emion_agent"
        cli.exec_command(f"mkdir -p {remote_dir}/models")

        sftp = cli.open_sftp()
        sftp.put(str(AGENT_SRC), f"{remote_dir}/agent.py")
        sftp.putfo(io.BytesIO(json.dumps(config, indent=2).encode()),
                   f"{remote_dir}/config.json")
        sftp.putfo(io.BytesIO(SERVICE_TEMPLATE.format(
            user=user, remote_dir=remote_dir).encode()),
            f"{remote_dir}/emion-agent.service")
        sftp.close()

        # restart agent detached; log to agent.log
        cmd = (f"pkill -f 'python3 {remote_dir}/agent.py' 2>/dev/null; sleep 1; "
               f"cd {remote_dir} && nohup python3 agent.py > agent.log 2>&1 & "
               f"sleep 1 && pgrep -f 'python3 {remote_dir}/agent.py' >/dev/null "
               f"&& echo STARTED || echo FAILED")
        _, stdout, stderr = cli.exec_command(cmd, timeout=30)
        out = stdout.read().decode() + stderr.read().decode()
        started = "STARTED" in out
        return {"ok": started, "detail": out.strip(), "remote_dir": remote_dir}
    finally:
        cli.close()


def stop_agent(host: str, user: str, port: int, password: str | None = None) -> dict:
    res = run_command(host, user, port,
                      "pkill -f 'python3 .*emion_agent/agent.py' && echo STOPPED || echo NOT_RUNNING",
                      password)
    return {"ok": True, "detail": res["stdout"].strip()}


def fetch_agent_log(host: str, user: str, port: int, password: str | None = None,
                    lines: int = 100) -> str:
    res = run_command(host, user, port, f"tail -n {lines} ~/emion_agent/agent.log 2>/dev/null",
                      password)
    return res["stdout"]


def reboot(host: str, user: str, port: int, password: str | None = None) -> dict:
    res = run_command(host, user, port, "sudo -n reboot || sudo reboot", password, timeout=10)
    return {"ok": res["exit_code"] == 0 or "closed" in res["stderr"].lower(),
            "detail": (res["stdout"] + res["stderr"]).strip()}
