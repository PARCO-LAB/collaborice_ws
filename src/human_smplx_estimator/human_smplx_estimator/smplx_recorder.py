"""Record the SMPL-X stream of human_smplx_estimator into an AMASS-style (stageii) .npz.

The output has the same keys/dtypes as e.g. AMASS/CMU/05/05_01_stageii.npz (SMPL-X, 165-D
`poses`, 16 betas, Z-up world), minus the mocap marker fields, which do not exist here.
"""
import os

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from scipy.spatial.transform import Rotation

from custom_msg.msg import SmplxArray
from human_smplx_estimator.amass import AMASS_NUM_BETAS, PelvisRest, R_CAM_TO_AMASS
from human_smplx_estimator.utils import find_multihmr

class SmplxRecorder(Node):
    def __init__(self):
        super().__init__('smplx_recorder')
        self.declare_parameter('topic', '/human_smplx')
        self.declare_parameter('output', 'smplx_recording.npz')
        self.declare_parameter('gender', 'neutral')
        self.declare_parameter('fps', 0.0)  # 0: estimate from message stamps
        self.declare_parameter('min_score', 0.0)
        self.declare_parameter('hold_on_miss', True)
        self.declare_parameter('camera_to_amass', True)
        self.declare_parameter('save_stamps', False)  # sidecar <output>_stamps.npy (seconds)
        self.declare_parameter(
            'smplx_model',
            os.path.join(find_multihmr(), 'models', 'smplx', 'SMPLX_NEUTRAL.npz'))

        self.output = os.path.expanduser(self.get_parameter('output').value)
        self.min_score = float(self.get_parameter('min_score').value)
        self.hold_on_miss = bool(self.get_parameter('hold_on_miss').value)
        self.rot = R_CAM_TO_AMASS if self.get_parameter('camera_to_amass').value else np.eye(3)
        self.pelvis_rest = PelvisRest(self.get_parameter('smplx_model').value)

        self.stamps, self.frames, self.betas = [], [], []
        self.last_pelvis = None
        self.misses = 0
        self.create_subscription(SmplxArray, self.get_parameter('topic').value, self.callback, 10)
        self.get_logger().info(f'Recording to {self.output} (Ctrl+C to save)')

    def pick(self, persons):
        """Follow one subject: best score first, then the detection nearest to the last pelvis."""
        persons = [p for p in persons if p.score >= self.min_score]
        if not persons:
            return None
        if self.last_pelvis is None:
            return max(persons, key=lambda p: p.score)
        return min(persons, key=lambda p: np.linalg.norm(np.array(p.transl) - self.last_pelvis))

    def callback(self, msg):
        person = self.pick(msg.persons)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if person is None:
            self.misses += 1
            if self.hold_on_miss and self.frames:
                self.stamps.append(stamp)
                self.frames.append(self.frames[-1])
            return
        self.last_pelvis = np.array(person.transl)

        # Rotate the whole body (global orientation and pelvis position) into the AMASS frame.
        global_orient = (Rotation.from_matrix(self.rot) *
                         Rotation.from_rotvec(person.global_orient)).as_rotvec()
        pelvis = self.rot @ np.array(person.transl)
        hands = np.concatenate([person.left_hand_pose, person.right_hand_pose])
        self.stamps.append(stamp)
        self.frames.append((global_orient, np.array(person.body_pose), np.array(person.jaw_pose),
                            hands, pelvis))
        self.betas.append(np.array(person.betas))

    def save(self):
        if not self.frames:
            self.get_logger().error('No frames recorded, nothing saved')
            return
        n = len(self.frames)
        root = np.stack([f[0] for f in self.frames])
        body = np.stack([f[1] for f in self.frames])
        jaw = np.stack([f[2] for f in self.frames])
        hands = np.stack([f[3] for f in self.frames])
        pelvis = np.stack([f[4] for f in self.frames])

        # One shape per sequence (like AMASS): median over frames, zero-padded to 16 betas.
        betas10 = np.median(np.stack(self.betas), axis=0)
        betas = np.zeros(AMASS_NUM_BETAS)
        betas[:min(len(betas10), AMASS_NUM_BETAS)] = betas10[:AMASS_NUM_BETAS]
        # SMPL-X: pelvis position = J0(betas) + transl; the rest pelvis is in the model's
        # canonical frame, which the AMASS frame conversion leaves unchanged.
        trans = pelvis - self.pelvis_rest(betas)
        eye = np.zeros((n, 6))

        fps = float(self.get_parameter('fps').value)
        if fps <= 0.0:
            dt = np.diff(self.stamps)
            fps = 1.0 / float(np.median(dt[dt > 0])) if np.any(dt > 0) else 30.0

        if self.get_parameter('save_stamps').value:
            np.save(os.path.splitext(self.output)[0] + '_stamps.npy', np.array(self.stamps))
        out_dir = os.path.dirname(os.path.abspath(self.output))
        os.makedirs(out_dir, exist_ok=True)
        np.savez(
            self.output,
            gender=np.array(self.get_parameter('gender').value),
            surface_model_type=np.array('smplx'),
            mocap_frame_rate=np.array(fps),
            mocap_time_length=np.array(n / fps),
            trans=trans.astype(np.float64),
            poses=np.concatenate([root, body, jaw, eye, hands], axis=1).astype(np.float64),
            betas=betas,
            num_betas=np.array(AMASS_NUM_BETAS),
            root_orient=root.astype(np.float64),
            pose_body=body.astype(np.float64),
            pose_hand=hands.astype(np.float64),
            pose_jaw=jaw.astype(np.float64),
            pose_eye=eye,
        )
        self.get_logger().info(f'Saved {n} frames @ {fps:.1f} fps ({self.misses} without detection) '
                               f'to {self.output}')


def main(args=None):
    rclpy.init(args=args)
    node = SmplxRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
