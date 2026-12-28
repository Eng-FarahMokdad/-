#!/usr/bin/env python3
import json
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseArray, Pose
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
import cv2
import numpy as np


class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')

        self.declare_parameter('calib_file', '')
        self.declare_parameter('show_window', True)
        self.declare_parameter('min_area', 20.0)

        calib_path = self.get_parameter('calib_file').get_parameter_value().string_value
        self.show_window = self.get_parameter('show_window').get_parameter_value().bool_value
        self.min_area = float(self.get_parameter('min_area').get_parameter_value().double_value)

        resolved_path = self._resolve_calib_path(calib_path)
        self.H = self._load_homography(resolved_path)

        self.subscription = self.create_subscription(
            Image,
            '/eye_in_hand_camera/image_raw',
            self.image_callback,
            10
        )

        self.detections_pub = self.create_publisher(PoseArray, '/puzzle_detections', 10)
        self.slots_pub = self.create_publisher(PoseArray, '/puzzle_slots', 10)

        self.bridge = CvBridge()
        self.get_logger().info('Camera Node Active (Closed-loop detections & slots)')

    def _resolve_calib_path(self, explicit_path: str) -> str:
        if explicit_path and os.path.exists(explicit_path):
            return explicit_path

        candidates = []
        try:
            share_dir = get_package_share_directory('arm_4dof_description')
            candidates.append(os.path.join(share_dir, 'config', 'calib.json'))
        except Exception:
            pass

        candidates.append(
            os.path.expanduser('~/ros2_ws_spu/src/arm_4dof_description/config/calib.json')
        )

        for path in candidates:
            if os.path.exists(path):
                return path
        return ''

    def _load_homography(self, path: str):
        if path and os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                H = np.array(data['H'], dtype=np.float64)
                if H.shape == (3, 3):
                    self.get_logger().info(f'Loaded homography from: {path}')
                    return H
            except Exception as e:
                self.get_logger().warn(f'Failed to load homography ({path}): {e}')
        self.get_logger().warn('No valid homography loaded; publishing pixel coords (calibration mode).')
        return None

    def _pixel_to_world(self, cx: float, cy: float):
        if self.H is None:
            return float(cx), float(cy)
        pt = np.array([[[float(cx), float(cy)]]], dtype=np.float64)
        mapped = cv2.perspectiveTransform(pt, self.H)[0][0]
        return float(mapped[0]), float(mapped[1])

    def image_callback(self, msg: Image):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'CV Bridge Error: {e}')
            return

        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)

        # نطاق موسّع قليلاً للأحمر لتفادي ظلال وإضاءة Gazebo
        lower_red1 = np.array([0, 70, 50])
        upper_red1 = np.array([15, 255, 255])
        lower_red2 = np.array([165, 70, 50])
        upper_red2 = np.array([180, 255, 255])
        red_mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

        kernel = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        red_px = int(cv2.countNonZero(red_mask))
        max_area = max([cv2.contourArea(c) for c in contours], default=0.0)
        self.get_logger().info(
            f'red_px={red_px}, contours={len(contours)}, max_area={max_area:.1f}',
            throttle_duration_sec=2.0
        )

        calibrated = self.H is not None
        frame_id = 'base_link' if calibrated else 'camera_link_optical'

        det_msg = PoseArray()
        det_msg.header = msg.header
        det_msg.header.frame_id = frame_id

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            cx, cy = x + w / 2.0, y + h / 2.0
            wx, wy = self._pixel_to_world(cx, cy)

            p = Pose()
            p.position.x = wx
            p.position.y = wy
            p.position.z = float(area)
            p.orientation.w = 1.0
            det_msg.poses.append(p)

            cv2.rectangle(cv_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(cv_image, (int(cx), int(cy)), 5, (255, 0, 0), -1)
            label = f"({wx:.3f},{wy:.3f})" if calibrated else f"px({int(cx)},{int(cy)})"
            cv2.putText(
                cv_image, label, (x, max(15, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2
            )

        self.detections_pub.publish(det_msg)

        slots_msg = PoseArray()
        slots_msg.header = det_msg.header
        self.slots_pub.publish(slots_msg)

        if self.show_window:
            cv2.imshow('Eye-in-Hand Camera View - Closed Loop', cv_image)
            cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.show_window:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
