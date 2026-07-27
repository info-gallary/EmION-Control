"""EmION-RPi node agent package.

The agent itself (agent.py) is a standalone stdlib-only script that is
SFTP'd to each Raspberry Pi — this __init__ only exists so the installed
control center can locate agent.py via `import node_agent`.
"""
