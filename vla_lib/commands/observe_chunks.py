#!/usr/bin/env python3
"""
vla chunks -- Live observer for /vla/action_chunk, /vla/metrics, /vla/instruction, and current FR3 joints.
"""

import argparse
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String


JOINTS = [f"fr3_joint{i}" for i in range(1, 8)]
LIMITS_DEG = np.degrees(
    [
        [-2.7437, 2.7437],
        [-1.7837, 1.7837],
        [-2.9007, 2.9007],
        [-3.0421, -0.1518],
        [-2.8065, 2.8065],
        [0.5445, 4.5169],
        [-3.0159, 3.0159],
    ]
)


class ChunksObserver(Node):
    def __init__(self):
        super().__init__("vla_chunks_observer")
        self.q_deg = None
        self.instruction = "pick up the object (default)"
        self.metrics = None
        self.latest_chunk = None
        self.chunk_count = 0

        self.create_subscription(JointState, "/joint_states", self._on_js, qos_profile_sensor_data)
        self.create_subscription(JointState, "/isaac_joint_states", self._on_js, qos_profile_sensor_data)
        self.create_subscription(String, "/vla/instruction", self._on_instr, 10)
        self.create_subscription(Float32MultiArray, "/vla/metrics", self._on_metrics, 10)
        self.create_subscription(Float32MultiArray, "/vla/action_chunk", self._on_chunk, 10)

    def _on_js(self, msg: JointState):
        idx = {n: i for i, n in enumerate(msg.name)}
        if all(n in idx for n in JOINTS):
            self.q_deg = np.degrees([msg.position[idx[n]] for n in JOINTS])

    def _on_instr(self, msg: String):
        text = msg.data.strip()
        if text:
            self.instruction = text

    def _on_metrics(self, msg: Float32MultiArray):
        if len(msg.data) >= 5:
            self.metrics = list(msg.data[:5])

    def _on_chunk(self, msg: Float32MultiArray):
        d = np.array(msg.data, dtype=np.float32)
        if len(d) < 5:
            return
        cid, h, dim = int(d[0]), int(d[3]), int(d[4])
        c = d[5:].reshape(h, dim)
        self.latest_chunk = (cid, h, dim, c)
        self.chunk_count += 1

    def render(self) -> str:
        lines = []
        lines.append("=" * 84)
        lines.append(f'  VLA ACTION CHUNKS OBSERVER | Instruction: "{self.instruction}"')
        if self.metrics is not None:
            cid, t_pre, t_inf, t_tot, obs_age = self.metrics
            lines.append(
                f"  Metrics: Chunk #{int(cid)} | T_pre={t_pre:.1f}ms | T_inf={t_inf:.1f}ms | "
                f"T_total={t_tot:.1f}ms | obs_age={obs_age:.1f}ms"
            )
        lines.append("=" * 84)

        if self.latest_chunk is None:
            lines.append("  Waiting for /vla/action_chunk ...")
            lines.append("=" * 84)
            return "\n".join(lines)

        cid, h, dim, c = self.latest_chunk
        arm_deg = np.degrees(c[:, :7])
        grip_mm = c[:, 7] * 1000.0
        mid = h // 2
        lines.append(
            f"  Chunk #{cid} (shape={h}x{dim}) | Gripper: {grip_mm[0]:.1f}mm -> {grip_mm[-1]:.1f}mm"
        )
        lines.append(
            "  Joint   Cur[deg]   Step0[deg]   Step25[deg]   Step49[deg]   Delta(0-Cur)    Limit[deg]        Status"
        )
        for i in range(7):
            cur_s = f"{self.q_deg[i]:+7.2f}" if self.q_deg is not None else "    n/a"
            dl_s = f"{arm_deg[0, i] - self.q_deg[i]:+7.2f} deg" if self.q_deg is not None else "        n/a"
            lo, hi = LIMITS_DEG[i]
            oob = np.any((arm_deg[:, i] < lo) | (arm_deg[:, i] > hi))
            st = "CLAMPED" if oob else "OK"
            lines.append(
                f"  j{i+1}      {cur_s}      {arm_deg[0, i]:+7.2f}       {arm_deg[mid, i]:+7.2f}       "
                f"{arm_deg[-1, i]:+7.2f}    {dl_s}   [{lo:+6.1f}, {hi:+6.1f}]   {st}"
            )
        lines.append("=" * 84)
        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Observe live /vla/action_chunk output")
    parser.add_argument("--once", action="store_true", help="Print the first chunk received and exit")
    parser.add_argument("--timeout", type=float, default=6.0, help="Max wait in seconds for --once (default: 6.0)")
    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = ChunksObserver()

    try:
        if args.once:
            t0 = time.monotonic()
            while rclpy.ok() and node.latest_chunk is None and (time.monotonic() - t0) < args.timeout:
                rclpy.spin_once(node, timeout_sec=0.05)
            print(node.render())
        else:
            is_tty = sys.stdout.isatty()
            last_drawn_count = -1
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                if node.chunk_count != last_drawn_count:
                    if is_tty:
                        sys.stdout.write("\033[2J\033[H")
                    sys.stdout.write(node.render() + "\n")
                    sys.stdout.write("Press Ctrl+C to exit.\n")
                    sys.stdout.flush()
                    last_drawn_count = node.chunk_count
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
