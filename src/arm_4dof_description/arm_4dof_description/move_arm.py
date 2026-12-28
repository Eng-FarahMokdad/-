#!/usr/bin/env python3
import math
import os
import re
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, PoseArray
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from control_msgs.action import FollowJointTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, PositionConstraint, JointConstraint, BoundingVolume
from shape_msgs.msg import SolidPrimitive


class VisionPickAndPlaceNode(Node):
    def __init__(self):
        super().__init__('move_arm_node')

        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        self.set_parameters([
            rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)
        ])

        self.declare_parameter('require_calibration', True)
        self.declare_parameter('max_pieces_per_cycle', 2)
        self.declare_parameter('required_stable_hits', 1)
        self.declare_parameter('scan_wait_sec', 3.0)
        self.declare_parameter('cache_ttl_sec', 8.0)
        self.declare_parameter('move_to_scan_on_startup', False)

        self.require_calibration = self.get_parameter('require_calibration').get_parameter_value().bool_value
        self.max_pieces_per_cycle = self.get_parameter('max_pieces_per_cycle').get_parameter_value().integer_value
        self.required_stable_hits = self.get_parameter('required_stable_hits').get_parameter_value().integer_value
        self.scan_wait_sec = float(self.get_parameter('scan_wait_sec').get_parameter_value().double_value)
        self.cache_ttl_sec = float(self.get_parameter('cache_ttl_sec').get_parameter_value().double_value)
        self.move_to_scan_on_startup = self.get_parameter('move_to_scan_on_startup').get_parameter_value().bool_value

        self._action_client = ActionClient(self, MoveGroup, '/move_action')
        self._traj_client = ActionClient(
            self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory'
        )
        self.delete_client = self.create_client(DeleteEntity, '/delete_entity')
        self.spawn_client = self.create_client(SpawnEntity, '/spawn_entity')

        self.base_sdf_xml = self._load_piece_sdf()

        self.approach_z = 0.098
        self.pick_z = 0.057
        self.lift_z = 0.155
        self.safe_lift_z = 0.115
        self.place_approach_z = 0.095
        self.place_bottom_z = 0.056
        self.spawn_above_table_z = 0.056

        self.scan_pose = (0.18, 0.0, 0.30)
        self.scan_joint_pose = [0.0, -0.20, -0.80, 0.9]

        self.safe_x_bounds = (0.16, 0.255)
        self.safe_y_bounds = (-0.10, 0.10)

        self.fallback_slots = [
            (0.22, -0.08),
            (0.22,  0.00),
            (0.22,  0.08),
        ]

        self.piece_names_pool = ['red_piece_1', 'red_piece_2', 'red_piece_3']
        self.used_slots = []
        self.processed_count = 0

        self._scan_stable_hits = 0
        self._at_scan_joint_pose = False

        self.latest_detections = []
        self._cached_detections = []
        self._cached_detections_mono = 0.0
        self.latest_slots = []
        self.detections_calibrated = False

        self._current_move_target = None
        self._current_vel_scale = 1.0
        self._move_retries = 0
        self._last_move_ok = False
        self._pause_timer = None

        self.step_queue = []

        self.detections_sub = self.create_subscription(
            PoseArray, '/puzzle_detections', self._detections_cb, 10
        )
        self.slots_sub = self.create_subscription(
            PoseArray, '/puzzle_slots', self._slots_cb, 10
        )

        self.get_logger().info("Waiting for /move_action and /arm_controller servers...")
        self._action_client.wait_for_server()
        self._traj_client.wait_for_server()
        self.get_logger().info("Connected! Capturing initial scan before any joint move...")

        if self.move_to_scan_on_startup:
            self.step_queue = [
                ('JOINT_MOVE', (self.scan_joint_pose, 2.0)),
                ('WAIT_SCAN', self.scan_wait_sec),
            ]
        else:
            self.step_queue = [
                ('WAIT_SCAN', self.scan_wait_sec),
            ]
        self.execute_next_step()

    def _cancel_pause_timer(self):
        if self._pause_timer is not None:
            self._pause_timer.cancel()
            self._pause_timer = None

    def _clear_detection_cache(self):
        self.latest_detections = []
        self._cached_detections = []
        self._cached_detections_mono = 0.0
        self._scan_stable_hits = 0

    def _detections_cb(self, msg: PoseArray):
        self.detections_calibrated = (msg.header.frame_id == 'base_link')
        if self.require_calibration and not self.detections_calibrated:
            self.latest_detections = []
            self._scan_stable_hits = 0
            return

        dets = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self.latest_detections = dets
        if dets:
            self._cached_detections = dets
            self._cached_detections_mono = time.monotonic()
            self._scan_stable_hits += 1
        else:
            self._scan_stable_hits = 0

    def _get_active_detections(self):
        if self.latest_detections:
            return self.latest_detections, True
        if (
            self._cached_detections
            and (time.monotonic() - self._cached_detections_mono) <= self.cache_ttl_sec
        ):
            return self._cached_detections, False
        return [], False

    def _slots_cb(self, msg: PoseArray):
        if msg.header.frame_id != 'base_link':
            return
        self.latest_slots = [(p.position.x, p.position.y) for p in msg.poses]

    @staticmethod
    def _dist(a, b) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _clamp_to_safe_workspace(self, x: float, y: float):
        safe_x = min(max(float(x), self.safe_x_bounds[0]), self.safe_x_bounds[1])
        safe_y = min(max(float(y), self.safe_y_bounds[0]), self.safe_y_bounds[1])
        return safe_x, safe_y

    def _select_pick_and_place(self):
        dets, is_live = self._get_active_detections()
        if not dets:
            return None
        if is_live and self._scan_stable_hits < self.required_stable_hits:
            return None

        ref_xy = (0.22, 0.0)
        px, py, _ = min(dets, key=lambda d: self._dist((d[0], d[1]), ref_xy))
        px, py = self._clamp_to_safe_workspace(px, py)

        candidates = self.latest_slots if self.latest_slots else self.fallback_slots
        occupied = [(d[0], d[1]) for d in dets] + self.used_slots

        chosen_slot = None
        for sx, sy in candidates:
            sx, sy = self._clamp_to_safe_workspace(sx, sy)
            if self._dist((sx, sy), (px, py)) < 0.025:
                continue
            if all(self._dist((sx, sy), occ) > 0.035 for occ in occupied):
                chosen_slot = (sx, sy)
                break

        if chosen_slot is None:
            sx, sy = candidates[self.processed_count % len(candidates)]
            chosen_slot = self._clamp_to_safe_workspace(sx, sy)

        if not is_live:
            self.get_logger().info(
                f"Using cached detection ({px:.3f}, {py:.3f}) after transient frame drop.",
                throttle_duration_sec=3.0
            )
        return (px, py), chosen_slot

    def _load_piece_sdf(self):
        candidate_rel_paths = [
            os.path.join('urdf', 'puzzle_piece.sdf'),
            os.path.join('worlds', 'puzzle_piece.sdf'),
            os.path.join('models', 'puzzle_piece.sdf'),
        ]
        try:
            pkg_share = get_package_share_directory('arm_4dof_description')
            for rel_path in candidate_rel_paths:
                sdf_path = os.path.join(pkg_share, rel_path)
                if os.path.exists(sdf_path):
                    with open(sdf_path, 'r', encoding='utf-8') as f:
                        return f.read()
        except Exception as e:
            self.get_logger().warn(f"Could not read puzzle_piece.sdf from share: {e}")

        return """<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="puzzle_piece">
    <static>false</static>
    <link name="piece_link">
      <inertial>
        <mass>0.02</mass>
        <inertia>
          <ixx>0.00005</ixx><ixy>0.0</ixy><ixz>0.0</ixz>
          <iyy>0.00005</iyy><iyz>0.0</iyz><izz>0.00005</izz>
        </inertia>
      </inertial>
      <visual name="white_frame_visual">
        <geometry><box><size>0.05 0.05 0.01</size></box></geometry>
        <material><ambient>1.0 1.0 1.0 1.0</ambient><diffuse>1.0 1.0 1.0 1.0</diffuse></material>
      </visual>
      <visual name="red_core_visual">
        <pose>0 0 0.001 0 0 0</pose>
        <geometry><box><size>0.035 0.035 0.012</size></box></geometry>
        <material><ambient>0.9 0.1 0.1 1.0</ambient><diffuse>0.9 0.1 0.1 1.0</diffuse></material>
      </visual>
      <collision name="piece_collision">
        <geometry><box><size>0.05 0.05 0.01</size></box></geometry>
      </collision>
    </link>
  </model>
</sdf>"""

    def _sdf_dynamic_for_piece(self, piece_name: str) -> str:
        xml = self.base_sdf_xml
        if re.search(r'<model\b[^>]*\bname\s*=\s*["\'][^"\']*["\']', xml):
            xml = re.sub(
                r'(<model\b[^>]*\bname\s*=\s*["\'])[^"\']*(["\'])',
                rf'\g<1>{piece_name}\g<2>',
                xml,
                count=1
            )
        if re.search(r'<static>\s*(true|false)\s*</static>', xml, flags=re.IGNORECASE):
            xml = re.sub(
                r'<static>\s*(true|false)\s*</static>',
                '<static>false</static>',
                xml,
                count=1,
                flags=re.IGNORECASE
            )
        return xml

    def _enqueue_next_piece_cycle(self):
        if self.processed_count >= self.max_pieces_per_cycle:
            last_xy = self.used_slots[-1] if self.used_slots else (0.22, 0.0)
            self.step_queue = [
                ('MOVE', ((last_xy[0], last_xy[1], self.safe_lift_z), 1.0)),
                ('DONE', None),
            ]
            self.execute_next_step()
            return

        selection = self._select_pick_and_place()
        if selection is None:
            if self.require_calibration and not self.detections_calibrated:
                self.get_logger().warn(
                    "Waiting for calibrated /puzzle_detections (base_link)...",
                    throttle_duration_sec=3.0
                )
            else:
                self.get_logger().info(
                    f"Scanning for puzzle pieces (hits={self._scan_stable_hits}/{self.required_stable_hits})...",
                    throttle_duration_sec=3.0
                )

            self.step_queue = [('WAIT_SCAN', self.scan_wait_sec)]
            self.execute_next_step()
            return

        self._at_scan_joint_pose = False

        (pick_x, pick_y), (place_x, place_y) = selection
        piece_name = self.piece_names_pool[self.processed_count % len(self.piece_names_pool)]
        self.processed_count += 1
        self.used_slots.append((place_x, place_y))

        self.step_queue = [
            ('MOVE', ((pick_x, pick_y, self.approach_z), 1.0)),
            ('MOVE', ((pick_x, pick_y, self.pick_z), 0.70)),
            ('PAUSE', 0.05),
            ('GRAB_PIECE', piece_name),
            ('VERIFY_GRAB', (piece_name, (pick_x, pick_y), 0)),
            ('MOVE', ((pick_x, pick_y, self.lift_z), 1.0)),
            ('MOVE', ((place_x, place_y, self.lift_z), 1.0)),
            ('MOVE', ((place_x, place_y, self.place_approach_z), 0.85)),
            ('MOVE', ((place_x, place_y, self.place_bottom_z), 0.65)),
            ('PAUSE', 0.05),
            ('PLACE_PIECE', (piece_name, (place_x, place_y, self.spawn_above_table_z))),
            ('VERIFY_PLACE', (piece_name, (place_x, place_y))),
            ('MOVE', ((place_x, place_y, self.safe_lift_z), 1.0)),
            ('WAIT_SCAN', 1.5),
        ]
        self.execute_next_step()

    def _delete_piece(self, piece_name: str):
        if not self._last_move_ok:
            self.get_logger().warn(f"Skipping GRAB & PLACE for {piece_name}: previous move did not succeed.")
            self.step_queue = [('WAIT_SCAN', self.scan_wait_sec)]
            self.execute_next_step()
            return

        if not self.delete_client.service_is_ready():
            self.get_logger().warn(f"/delete_entity not ready; skipping GRAB for {piece_name}.")
            self.execute_next_step()
            return

        req = DeleteEntity.Request()
        req.name = piece_name
        future = self.delete_client.call_async(req)

        def _on_del(f):
            try:
                res = f.result()
                ok = getattr(res, 'success', True)
                self.get_logger().info(f"DeleteEntity [{piece_name}] -> success={ok}")
                if ok:
                    self._clear_detection_cache()
            except Exception as e:
                self.get_logger().warn(f"DeleteEntity error for {piece_name}: {e}")
            self.execute_next_step()

        future.add_done_callback(_on_del)

    def _spawn_dynamic_at(self, piece_name: str, pose_xyz):
        if not self._last_move_ok:
            self.get_logger().warn(f"Skipping PLACE for {piece_name}: previous move did not succeed.")
            self.execute_next_step()
            return

        if not self.spawn_client.service_is_ready():
            self.get_logger().warn(f"/spawn_entity not ready; skipping PLACE for {piece_name}.")
            self.execute_next_step()
            return

        px, py, pz = pose_xyz
        safe_z = max(float(pz), self.spawn_above_table_z)
        sdf_xml = self._sdf_dynamic_for_piece(piece_name)

        def _do_spawn():
            req = SpawnEntity.Request()
            req.name = piece_name
            req.xml = sdf_xml
            req.robot_namespace = ''
            req.initial_pose = self._create_pose(px, py, safe_z)
            req.reference_frame = 'world'
            future = self.spawn_client.call_async(req)

            def _on_spawn(sf):
                try:
                    res = sf.result()
                    self.get_logger().info(f"SpawnEntity [{piece_name}] -> success={getattr(res, 'success', True)}")
                except Exception as e:
                    self.get_logger().warn(f"SpawnEntity error for {piece_name}: {e}")
                self.execute_next_step()

            future.add_done_callback(_on_spawn)

        if self.delete_client.service_is_ready():
            del_req = DeleteEntity.Request()
            del_req.name = piece_name
            del_future = self.delete_client.call_async(del_req)
            del_future.add_done_callback(lambda _df: _do_spawn())
        else:
            _do_spawn()

    def send_joint_goal(self, positions, duration_sec=2.0):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4']
        pt = JointTrajectoryPoint()
        pt.positions = [float(v) for v in positions]
        pt.time_from_start.sec = int(duration_sec)
        pt.time_from_start.nanosec = int((duration_sec - int(duration_sec)) * 1e9)
        goal.trajectory.points = [pt]

        self.get_logger().info(f"Moving joints -> {positions}")
        fut = self._traj_client.send_goal_async(goal)

        def _on_goal(gf):
            try:
                gh = gf.result()
            except Exception as e:
                self.get_logger().warn(f"Joint goal response error: {e}")
                self._last_move_ok = False
                self._at_scan_joint_pose = False
                self.execute_next_step()
                return
            if gh is None or not gh.accepted:
                self._last_move_ok = False
                self._at_scan_joint_pose = False
                self.execute_next_step()
                return
            rfut = gh.get_result_async()

            def _on_res(rf):
                try:
                    wrapped = rf.result()
                    err = getattr(wrapped.result, 'error_code', 1) if wrapped is not None else 1
                except Exception:
                    err = 1
                self._last_move_ok = (err == 0)
                self._at_scan_joint_pose = (
                    self._last_move_ok
                    and len(positions) == len(self.scan_joint_pose)
                    and all(abs(float(a) - float(b)) < 1e-3 for a, b in zip(positions, self.scan_joint_pose))
                )
                self.execute_next_step()

            rfut.add_done_callback(_on_res)

        fut.add_done_callback(_on_goal)

    def execute_next_step(self):
        if not self.step_queue:
            self._enqueue_next_piece_cycle()
            return

        action_type, data = self.step_queue.pop(0)

        if action_type == 'PAUSE':
            self._pause_timer = self.create_timer(
                float(data),
                lambda: (self._cancel_pause_timer(), self.execute_next_step())
            )
            return

        if action_type == 'WAIT_SCAN':
            def _after_scan():
                self._cancel_pause_timer()
                self._enqueue_next_piece_cycle()

            self._pause_timer = self.create_timer(float(data), _after_scan)
            return

        if action_type == 'JOINT_MOVE':
            positions, duration_sec = data
            self.send_joint_goal(positions, duration_sec)
            return

        if action_type == 'VERIFY_GRAB':
            piece_name, pick_xy, retries = data
            dets, _ = self._get_active_detections()
            if self.detections_calibrated and dets:
                still_there = any(
                    self._dist((d[0], d[1]), pick_xy) < 0.03 for d in dets
                )
                if still_there and retries < 1:
                    self.step_queue = [
                        ('GRAB_PIECE', piece_name),
                        ('VERIFY_GRAB', (piece_name, pick_xy, retries + 1)),
                    ] + self.step_queue
            self.execute_next_step()
            return

        if action_type == 'VERIFY_PLACE':
            piece_name, place_xy = data
            dets, _ = self._get_active_detections()
            if self.detections_calibrated and dets:
                present = any(
                    self._dist((d[0], d[1]), place_xy) < 0.04 for d in dets
                )
                self.get_logger().info(f"Feedback PLACE [{piece_name}] -> detected={present}")
            self.execute_next_step()
            return

        if action_type == 'DONE':
            self.get_logger().info("Closed-loop Vision Pick & Place cycle finished!")
            return

        if action_type == 'GRAB_PIECE':
            self._delete_piece(data)
            return

        if action_type == 'PLACE_PIECE':
            piece_name, pose_xyz = data
            self._spawn_dynamic_at(piece_name, pose_xyz)
            return

        if action_type == 'MOVE':
            self._at_scan_joint_pose = False
            target_xyz, vel_scale = data
            self._current_move_target = target_xyz
            self._current_vel_scale = vel_scale
            self._move_retries = 0
            x, y, z = target_xyz
            self.send_move_goal(x, y, z, vel_scale)

    def send_move_goal(self, x, y, z, vel_scale=1.0):
        goal_msg = MoveGroup.Goal()
        goal_msg.request.group_name = "arm"
        goal_msg.request.num_planning_attempts = 2
        goal_msg.request.allowed_planning_time = 1.5
        goal_msg.request.max_velocity_scaling_factor = min(float(vel_scale), 1.0)
        goal_msg.request.max_acceleration_scaling_factor = min(float(vel_scale) * 0.95, 0.95)

        pos_constraint = PositionConstraint()
        pos_constraint.header.frame_id = "base_link"
        pos_constraint.header.stamp = self.get_clock().now().to_msg()
        pos_constraint.link_name = "suction_tip_link"
        pos_constraint.weight = 1.0

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        tol = 0.035 if z >= 0.14 else 0.030
        box.dimensions = [tol, tol, tol]

        bv = BoundingVolume()
        bv.primitives.append(box)
        bv.primitive_poses.append(self._create_pose(x, y, z))
        pos_constraint.constraint_region = bv

        j1_constraint = JointConstraint()
        j1_constraint.joint_name = "joint_1"
        j1_constraint.position = 0.0
        j1_constraint.tolerance_above = 0.55
        j1_constraint.tolerance_below = 0.55
        j1_constraint.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(pos_constraint)
        constraints.joint_constraints.append(j1_constraint)
        goal_msg.request.goal_constraints.append(constraints)
        goal_msg.planning_options.plan_only = False

        self.get_logger().info(f"Moving suction_tip_link -> X:{x:.3f}, Y:{y:.3f}, Z:{z:.3f} (tol={tol})")
        send_goal_future = self._action_client.send_goal_async(goal_msg)
        send_goal_future.add_done_callback(self.goal_response_callback)

    def _create_pose(self, x, y, z):
        p = Pose()
        p.position.x = float(x)
        p.position.y = float(y)
        p.position.z = float(z)
        p.orientation.w = 1.0
        return p

    def goal_response_callback(self, future):
        try:
            goal_handle = future.result()
        except Exception as e:
            self.get_logger().warn(f"Goal response error: {e}")
            goal_handle = None

        if goal_handle is None or not goal_handle.accepted:
            self._last_move_ok = False
            self.step_queue = [('WAIT_SCAN', self.scan_wait_sec)]
            self.execute_next_step()
            return

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        try:
            wrapped = future.result()
            res = wrapped.result if wrapped is not None else None
            err_code = getattr(res.error_code, 'val', 1) if res is not None else 1
        except Exception:
            err_code = 1

        if err_code not in (1, 99999) and self._current_move_target is not None and self._move_retries < 1:
            self._move_retries += 1
            x, y, z = self._current_move_target
            self.get_logger().warn(f"Move failed (code={err_code}), retrying (1/1)...")
            self.send_move_goal(x, y, z, self._current_vel_scale)
            return

        self._last_move_ok = (err_code == 1)
        if not self._last_move_ok:
            self.get_logger().warn(f"Move finished with error code={err_code}")
        self.execute_next_step()


def main(args=None):
    rclpy.init(args=args)
    node = VisionPickAndPlaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._cancel_pause_timer()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
