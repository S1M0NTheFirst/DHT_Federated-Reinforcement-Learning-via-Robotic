"""SSH connection reuse for task4 copies and control commands.

The cluster's sshd drops bursts of new connections (calibration run 169706:
13 refused/closed connections when 4 robots migrated in the same second, each
copy needing 2 fresh ssh handshakes), and every handshake (~0.5 s) lands
inside DHT-FRL's window before Publish. run.sh therefore opens one persistent
ssh master per ordered node pair at job start (t4_lib.sh start_mux); here the
copy and control commands are pointed at those masters.

  - ControlMaster=no: a client only USES an existing master; if the socket is
    missing or the master refuses a session, ssh falls back to a direct
    connection, so nothing can hang on the mux.
  - Robot launches (long-lived sessions) are NOT multiplexed: they keep their
    own connections, as in task2/task3 (per-master MaxSessions limits).

T4_SSH_MUX=0 disables it (direct connections, task3 behaviour).
"""
from __future__ import annotations

import os

MUX_PATH = "/tmp/t4mux_%u_%h_%p"
MUX_CLIENT = f"-o ControlMaster=no -o ControlPath={MUX_PATH}"


def enabled() -> bool:
    return os.environ.get("T4_SSH_MUX", "1") == "1"


def apply() -> str:
    """Patch task3's runner (and the modules that copied its constants);
    returns the copy-ssh command string to use."""
    import runner as e1                      # task3 Exp1 runner
    import exp6_runner                       # imported _SSH_COPY by name
    if enabled():
        if "ControlPath" not in e1._SSH_COPY:
            e1._SSH_COPY = (e1._SSH_COPY.replace("ConnectTimeout=10", "ConnectTimeout=5")
                            + " " + MUX_CLIENT)
        if "ControlMaster=no" not in e1._CTRL_ALIVE:
            e1._CTRL_ALIVE.extend(["-o", "ControlMaster=no", "-o", f"ControlPath={MUX_PATH}"])
    exp6_runner._SSH_COPY = e1._SSH_COPY
    return e1._SSH_COPY
