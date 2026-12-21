#!/usr/bin/env python3
"""Exp4 ring-host process: exp3_ring_host.py (exp2's ring host + `stats` +
welcome-once), under its own file name so exp4's cleanup
(pkill -f exp4_ring_host.py) never touches an exp2/exp3 ring on the same nodes.
Runs both the ring processes and the robot's own peer."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "exp3_overlay_scale"))

import exp3_ring_host  # noqa: E402  (applies the patches)

if __name__ == "__main__":
    exp3_ring_host.drh.main()
