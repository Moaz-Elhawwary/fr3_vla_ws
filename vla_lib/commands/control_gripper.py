#!/usr/bin/env python3
"""
vla gripper <open|close|grasp|move WIDTH_M> -- Direct FR3 gripper control.
Publishes to BOTH:
  1. /isaac_joint_commands (sensor_msgs/JointState for fr3_finger_joint1 & fr3_finger_joint2 in Isaac Sim)
  2. /gripper/gripper_position_controller/commands (std_msgs/Float64MultiArray for CRISP / real Franka Hand)

Actions:
  open   : Open fully to +0.0185 m/finger (80 mm gap).
  close  : Smoothly close all the way to -0.0215 m/finger (0 mm gap).
  grasp  : Smoothly & slowly close until the fingers grip an object (auto contact/stall
           detection + gentle squeeze hold), without crushing or fully closing.
  move M : Move to a specific per-finger position in meters [-0.0215..0.0185].
"""

import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


MIN_FINGER_M = -0.0215  # -0.0215 m per finger = 0 mm total opening (closed, custom fin-ray gripper)
MAX_FINGER_M = 0.0185   # +0.0185 m per finger = 80 mm total opening (open, custom fin-ray gripper)


def main():
    parser = argparse.ArgumentParser(description="Control FR3 gripper (Isaac Sim + CRISP)")
    parser.add_argument("action", choices=["open", "close", "grasp", "move"], help="Gripper action")
    parser.add_argument("width", nargs="?", type=float, default=None, help="Target per-finger position in meters [-0.0215..0.0185] (for 'move')")
    parser.add_argument("--speed", type=float, default=None, help="Closing speed in m/s per finger for smooth ramp (default: 0.018 for grasp, 0.025 for close)")
    parser.add_argument("--squeeze", type=float, default=0.003, help="Extra preload past contact in meters/finger for 'grasp' (default: 0.003 = 3 mm)")
    parser.add_argument("--gap", type=float, default=None, help="Optional target total gap in mm for 'grasp' (e.g. --gap 26) instead of auto contact stop")
    parser.add_argument("--duration", type=float, default=0.4, help="Max burst duration in seconds for open/move delivery (default: 0.4)")
    parser.add_argument("--rate", type=float, default=500.0, help="Publish rate in Hz to win over 1kHz arm commands on /isaac_joint_commands (default: 500)")
    args, ros_args = parser.parse_known_args()

    if args.action == "open":
        target_pos = MAX_FINGER_M
        crisp_val = 1.0
    elif args.action == "close":
        target_pos = MIN_FINGER_M
        crisp_val = 0.0
    elif args.action == "grasp":
        if args.gap is not None:
            target_pos = max(MIN_FINGER_M, min(MAX_FINGER_M, MIN_FINGER_M + (float(args.gap) / 2000.0)))
        else:
            target_pos = MIN_FINGER_M
        crisp_val = 0.0
    else:
        if args.width is None:
            print(f"Error: 'move' requires a per-finger target in meters [{MIN_FINGER_M}..{MAX_FINGER_M}], e.g. 'vla gripper move 0.0'")
            raise SystemExit(1)
        target_pos = max(MIN_FINGER_M, min(MAX_FINGER_M, float(args.width)))
        crisp_val = 1.0 if target_pos >= (MIN_FINGER_M + 0.015) else 0.0

    rclpy.init(args=ros_args)
    node = Node("vla_gripper_cmd")
    isaac_pub = node.create_publisher(JointState, "/isaac_joint_commands", 10)
    crisp_pub = node.create_publisher(Float64MultiArray, "/gripper/gripper_position_controller/commands", 10)

    latest_fingers: dict[str, float] = {}

    def _on_isaac_js(msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            if name in ("fr3_finger_joint1", "fr3_finger_joint2"):
                latest_fingers[name] = float(pos)

    qos_be = QoSProfile(
        reliability=ReliabilityPolicy.BEST_EFFORT,
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
    )
    node.create_subscription(JointState, "/isaac_joint_states", _on_isaac_js, qos_be)

    try:
        # Wait briefly for DDS discovery and initial /isaac_joint_states reading
        t0 = time.monotonic()
        while rclpy.ok() and (time.monotonic() - t0) < 3.0:
            rclpy.spin_once(node, timeout_sec=0.02)
            has_sub = isaac_pub.get_subscription_count() > 0 or crisp_pub.get_subscription_count() > 0
            has_js = "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers
            if has_sub and (has_js or (time.monotonic() - t0) >= 0.4):
                break

        js = JointState()
        js.name = ["fr3_finger_joint1", "fr3_finger_joint2"]

        crisp_msg = Float64MultiArray()
        crisp_msg.data = [crisp_val]
        for _ in range(3):
            crisp_pub.publish(crisp_msg)

        period = 1.0 / max(50.0, float(args.rate))
        contact_detected = False
        final_cmd = target_pos

        if args.action in ("grasp", "close"):
            # Smooth linear ramp from current measured position toward target_pos
            if "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers:
                start_pos = 0.5 * (latest_fingers["fr3_finger_joint1"] + latest_fingers["fr3_finger_joint2"])
            else:
                start_pos = MAX_FINGER_M

            speed = float(args.speed) if args.speed is not None else (0.018 if args.action == "grasp" else 0.025)
            speed = max(0.002, min(0.15, speed))
            squeeze_m = max(0.001, float(args.squeeze))
            auto_contact = (args.action == "grasp" and args.gap is None)

            dist = start_pos - target_pos
            ramp_dur = max(0.15, abs(dist) / speed)
            t_start = time.monotonic()
            stall_since = None
            prev_meas = start_pos
            prev_meas_t = t_start
            cmd_pos = start_pos

            while rclpy.ok():
                now = time.monotonic()
                elapsed = now - t_start
                alpha = min(1.0, elapsed / ramp_dur)
                cmd_pos = start_pos + (target_pos - start_pos) * alpha

                js.header.stamp = node.get_clock().now().to_msg()
                js.position = [cmd_pos, cmd_pos]
                isaac_pub.publish(js)
                rclpy.spin_once(node, timeout_sec=0.0)

                if auto_contact and elapsed >= 0.15 and "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers:
                    meas = 0.5 * (latest_fingers["fr3_finger_joint1"] + latest_fingers["fr3_finger_joint2"])
                    dt = now - prev_meas_t
                    vel = (meas - prev_meas) / dt if dt >= 0.04 else -1.0
                    if dt >= 0.04:
                        prev_meas = meas
                        prev_meas_t = now

                    lag = meas - cmd_pos  # positive when object resists closing
                    if lag >= squeeze_m and abs(vel) < 0.008:
                        if stall_since is None:
                            stall_since = now
                        elif (now - stall_since) >= 0.12:
                            contact_detected = True
                            final_cmd = max(MIN_FINGER_M, min(MAX_FINGER_M, meas - squeeze_m))
                            break
                    else:
                        stall_since = None

                if alpha >= 1.0:
                    final_cmd = target_pos
                    break
                time.sleep(period)

            # Hold burst at final_cmd so Isaac Sim locks onto the exact hold position
            t_hold = time.monotonic()
            js.position = [final_cmd, final_cmd]
            while rclpy.ok() and (time.monotonic() - t_hold) < 0.25:
                js.header.stamp = node.get_clock().now().to_msg()
                isaac_pub.publish(js)
                rclpy.spin_once(node, timeout_sec=0.0)
                time.sleep(period)
        else:
            # Direct high-rate burst for 'open' and 'move'
            js.position = [target_pos, target_pos]
            max_dur = max(0.1, float(args.duration))
            min_dur = 0.08
            t_start = time.monotonic()
            reached = False

            while rclpy.ok() and (time.monotonic() - t_start) < max_dur:
                js.header.stamp = node.get_clock().now().to_msg()
                isaac_pub.publish(js)
                rclpy.spin_once(node, timeout_sec=0.0)
                elapsed = time.monotonic() - t_start
                if elapsed >= min_dur and "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers:
                    f1 = latest_fingers["fr3_finger_joint1"]
                    f2 = latest_fingers["fr3_finger_joint2"]
                    if abs(f1 - target_pos) <= 0.002 and abs(f2 - target_pos) <= 0.002:
                        reached = True
                        break
                time.sleep(period)

            t_settle = time.monotonic()
            while rclpy.ok() and not reached and (time.monotonic() - t_settle) < 0.8:
                rclpy.spin_once(node, timeout_sec=0.02)
                if "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers:
                    f1 = latest_fingers["fr3_finger_joint1"]
                    f2 = latest_fingers["fr3_finger_joint2"]
                    if abs(f1 - target_pos) <= 0.002 and abs(f2 - target_pos) <= 0.002:
                        reached = True
                        break

        if "fr3_finger_joint1" in latest_fingers and "fr3_finger_joint2" in latest_fingers:
            meas_pos = 0.5 * (latest_fingers["fr3_finger_joint1"] + latest_fingers["fr3_finger_joint2"])
            meas_gap_mm = (meas_pos - MIN_FINGER_M) * 2000.0
            status = "GRIPPED" if contact_detected else ("OK" if abs(meas_pos - final_cmd) <= 0.003 else "HOLDING")
            meas_str = f"measured={meas_pos*1000:.1f}mm/finger (gap {meas_gap_mm:.1f}mm, {status})"
        else:
            meas_str = "measured=n/a (Isaac Sim not publishing /isaac_joint_states)"

        gap_mm = (final_cmd - MIN_FINGER_M) * 2000.0
        print(
            f"Gripper -> {args.action.upper()} | hold={final_cmd*1000:.1f}mm/finger "
            f"(gap {gap_mm:.1f}mm) | {meas_str} | "
            f"subs: isaac={isaac_pub.get_subscription_count()}, crisp={crisp_pub.get_subscription_count()}"
        )
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
