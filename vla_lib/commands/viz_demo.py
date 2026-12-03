#!/usr/bin/env python3
"""
vla viz-demo -- Launch Rerun web viewer (lerobot-dataset-viz) for learning_demo only.

Usage:
  vla viz-demo [EPISODE_INDEX] [--port 9090]
  vla vd [EPISODE_INDEX]
"""

import argparse
import os
import subprocess
import sys

DEMO_REPO_ID = "moaz/learning_demo"
DEMO_ROOT = "/root/fr3_vla_ws/learning_demo/dataset"


def main():
    parser = argparse.ArgumentParser(
        description="Visualize moaz/learning_demo dataset in Rerun web viewer."
    )
    parser.add_argument(
        "episode",
        nargs="?",
        type=int,
        default=0,
        help="Episode index to visualize (default: 0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9090,
        help="Web viewer port (default: 9090)",
    )
    args = parser.parse_args()

    if not os.path.isdir(DEMO_ROOT):
        print(
            f"[viz-demo] Dataset not found at {DEMO_ROOT}. Run 'vla conv --demo' first.",
            file=sys.stderr,
        )
        sys.exit(1)

    cmd = [
        "lerobot-dataset-viz",
        "--repo-id",
        DEMO_REPO_ID,
        "--root",
        DEMO_ROOT,
        "--episode-index",
        str(args.episode),
        "--mode",
        "distant",
        "--web-port",
        str(args.port),
    ]
    print(
        f"[viz-demo] Opening {DEMO_REPO_ID} (episode {args.episode}) -> "
        f"http://localhost:{args.port}/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy&renderer=webgl"
    )
    print("[viz-demo] Press Ctrl+C to stop.")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
