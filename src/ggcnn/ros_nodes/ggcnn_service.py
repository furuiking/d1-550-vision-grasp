#!/usr/bin/env python3
"""Serve a fresh, calibrated camera-frame prediction for each accepted request."""
import threading
import time

import cv2
import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo

from ggcnn.depth import best_grasp, process_depth_image
from ggcnn.ggcnn_torch import model_status, predict
from ggcnn.srv import GraspPrediction, GraspPredictionResponse


class GGCNNService:
    def __init__(self):
        self.lock = threading.Lock()
        self.bridge = CvBridge()
        self.camera = rospy.get_param('~camera')
        self.timeout = float(rospy.get_param('~capture_timeout', 5.0))
        self.center_block = rospy.get_param('~center_block', False)
        self.min_width = float(rospy.get_param('~min_grasp_width', 0.005))
        self.img_pub = rospy.Publisher('~visualisation', Image, queue_size=1)
        rospy.loginfo("GG-CNN model: %s", model_status())
        self.service = rospy.Service('~predict', GraspPrediction, self.handle)

    def handle(self, _request):
        if not self.lock.acquire(blocking=False):
            rospy.logwarn("Prediction already in progress")
            return GraspPredictionResponse(success=False)
        try:
            return self.compute()
        except Exception as exc:
            rospy.logerr("GG-CNN request failed: %s", exc)
            return GraspPredictionResponse(success=False)
        finally:
            self.lock.release()

    def capture(self):
        # Gazebo's depth plugin publishes CameraInfo only with an active image subscriber.
        frames = {}
        ready = threading.Event()

        def receive(message, key):
            frames.setdefault(key, message)
            if len(frames) == 2:
                ready.set()

        subscriptions = []
        try:
            for key, msg_type in [('info_topic', CameraInfo), ('depth_topic', Image)]:
                subscriptions.append(rospy.Subscriber(
                    self.camera[key], msg_type, receive, callback_args=key,
                    queue_size=1, buff_size=2**22))
            end = time.monotonic() + self.timeout
            while not ready.wait(0.1):
                if rospy.is_shutdown() or time.monotonic() >= end:
                    raise RuntimeError("timeout acquiring camera information and depth")
            return frames['info_topic'], frames['depth_topic']
        finally:
            for subscription in subscriptions:
                subscription.unregister()

    def compute(self):
        cam = self.camera
        info, msg = self.capture()
        if (msg.width, msg.height) != (info.width, info.height):
            raise ValueError("depth and CameraInfo resolutions differ")
        if msg.header.frame_id != cam['camera_frame'] or info.header.frame_id != msg.header.frame_id:
            raise ValueError("depth and calibration must use the configured optical frame")
        raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if msg.encoding == '16UC1':
            raw = raw.astype(np.float32) * 0.001
        elif msg.encoding != '32FC1':
            raise ValueError("expected 16UC1 (mm) or 32FC1 (m)")
        size, offset = int(cam['crop_size']), int(cam['crop_y_offset'])
        depth, mask = process_depth_image(raw, size, 300, True, offset)
        score, _, widths, _ = predict(depth, process_depth=False, depth_nan_mask=mask)
        x, y, z, width, quality = best_grasp(
            depth, mask, score, widths, info.K, raw.shape, size, offset,
            cam['min_depth'], cam['max_depth'], self.min_width, self.center_block)
        result = GraspPredictionResponse(success=True)
        grasp = result.best_grasp
        grasp.header = msg.header
        grasp.pose.position.x, grasp.pose.position.y, grasp.pose.position.z = x, y, z
        grasp.pose.orientation.w = 1.0  # Use a fixed tool orientation for this demo.
        grasp.width, grasp.quality = width, quality
        if self.img_pub.get_num_connections():
            heatmap = cv2.applyColorMap((score * 255).astype(np.uint8), cv2.COLORMAP_JET)
            preview = self.bridge.cv2_to_imgmsg(heatmap, encoding="bgr8")
            preview.header = msg.header
            self.img_pub.publish(preview)
        return result


if __name__ == '__main__':
    rospy.init_node('ggcnn_service')
    node = GGCNNService()
    rospy.spin()
