"""ROS 2 node wrapping swarm.session.SwarmSession.

NOT RUN: ROS 2 was not available where this was written. The control logic it calls is the same
tested Python code used by scripts/run_sim.py and scripts/run_hardware.py; this file only moves
data between ROS 2 and that code.

Parameters: config (YAML path), mode ('sim' | 'hardware'), autostart (bool: start as soon as READY)
Publishes : /swarm/status (std_msgs/String, JSON), /drone_<id>/estimate and /drone_<id>/target
            (geometry_msgs/PoseStamped, arena frame, metres)
Subscribes: /swarm/land (std_msgs/Empty), /swarm/estop (std_msgs/Empty)
Services  : /swarm/start (std_srvs/Trigger)
"""
import json
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from swarm.config import load_config
from swarm.session import ABORTED, DONE, FLYING, READY, SwarmSession


class SwarmNode(Node):
    def __init__(self):
        super().__init__("swarm_node")
        self.declare_parameter("config", "/app/configs/task2_circle.yaml")
        self.declare_parameter("mode", "sim")
        self.declare_parameter("autostart", False)
        cfg = load_config(self.get_parameter("config").value)
        self.cfg = cfg
        self.mode = self.get_parameter("mode").value
        self.t0 = time.monotonic()
        self.world = None
        self._grabber = None
        self._links = {}

        if self.mode == "sim":
            from swarm.formations import formation_xy
            from swarm.sim import SimDroneLink, SimPositionSource, SimWorld

            self.world = SimWorld(cfg, formation_xy(cfg))
            links = {d.id: SimDroneLink(self.world, d.id) for d in cfg.drones}
            for link in links.values():
                link.connect()
            source = SimPositionSource(self.world)
            truth_fn = self.world.truth
        else:
            from swarm.camera import CameraGrabber
            from swarm.hardware import PlutoAltitudeSource, PlutoDrone
            from swarm.vision import ArucoTracker, CameraModel, CompositeSource, VisionPositionSource

            v = cfg.vision
            links = {}
            for s in cfg.drones:
                d = PlutoDrone(s.id, s.ip, cfg.hardware.port, altitude_latency=cfg.hardware.altitude_latency)
                d.connect()
                links[s.id] = d
            self._links = links
            alt = PlutoAltitudeSource(links)
            tracker = ArucoTracker(
                CameraModel.from_json(v.calibration_file), {s.marker_id: s.id for s in cfg.drones}, v.dictionary,
                v.marker_height, v.min_marker_px,
                arena=(cfg.arena.x_min, cfg.arena.x_max, cfg.arena.y_min, cfg.arena.y_max),
            )
            self._grabber = CameraGrabber(v.source, v.camera_latency, v.frame_width, v.frame_height)
            self._grabber.start()
            source = CompositeSource(VisionPositionSource(tracker, self._grabber.get_new, alt.height_fn), alt)
            truth_fn = None

        self.session = SwarmSession(cfg, links, source, truth_fn=truth_fn)
        self.status_pub = self.create_publisher(String, "/swarm/status", 10)
        self.est_pub = {d.id: self.create_publisher(PoseStamped, f"/drone_{d.id}/estimate", 10) for d in cfg.drones}
        self.tgt_pub = {d.id: self.create_publisher(PoseStamped, f"/drone_{d.id}/target", 10) for d in cfg.drones}
        self.create_subscription(Empty, "/swarm/land", lambda m: self.session.request_land(), 10)
        self.create_subscription(Empty, "/swarm/estop", lambda m: self.session.request_estop(), 10)
        self.create_service(Trigger, "/swarm/start", self._on_start)
        self.timer = self.create_timer(cfg.dt, self._tick)
        if self.session.state == ABORTED:
            self.get_logger().error(f"pre-flight failed: {self.session.error}")

    def _on_start(self, req, resp):
        if self.session.state != READY:
            resp.success, resp.message = False, f"not ready (state={self.session.state})"
        else:
            self.session.request_start()
            resp.success, resp.message = True, "starting"
        return resp

    def _now(self):
        return time.monotonic() - self.t0

    def _tick(self):
        t = self._now()
        if self.world is not None:
            self.world.advance_to(t)
        prev = self.session.state
        state = self.session.step(t)
        if state != prev:
            self.get_logger().info(f"session state: {prev} -> {state}")
        if state == READY and self.get_parameter("autostart").value:
            self.session.request_start()
        stamp = self.get_clock().now().to_msg()
        ctl = self.session.ctl
        snap = ctl.snapshot()
        for k, i in enumerate(ctl.ids):
            for pub, arr in ((self.est_pub[i], snap["est"][k]), (self.tgt_pub[i], snap["ref"][k])):
                m = PoseStamped()
                m.header.stamp, m.header.frame_id = stamp, "arena"
                m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in arr)
                m.pose.orientation.w = 1.0
                pub.publish(m)
        msg = String()
        msg.data = json.dumps({
            "state": state, "mode": snap["mode"], "phase": snap["phase"], "plan_t": snap["plan_t"],
            "err_m": [round(float(e), 4) for e in snap["err"]],
            "min_sep_m": None if snap["min_sep"] == float("inf") else round(float(snap["min_sep"]), 4),
            "warnings": ctl.events.count("WARN"), "errors": ctl.events.count("ERROR"),
        })
        self.status_pub.publish(msg)
        if state == DONE:
            self.get_logger().info("flight complete")
            self.timer.cancel()

    def destroy_node(self):
        if self._grabber:
            self._grabber.stop()
        for d in self._links.values():
            d.disconnect()
        super().destroy_node()


def main():
    rclpy.init()
    node = SwarmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.session.request_land()
    finally:
        node.destroy_node()
        rclpy.shutdown()
