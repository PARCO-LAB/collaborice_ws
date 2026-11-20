std_msgs/Header header
uint32 person_id
float32 score
float32[] betas              # shape coefficients (10)
float32[] global_orient      # axis-angle (3)
float32[] body_pose          # axis-angle, 21 joints (63)
float32[] left_hand_pose     # axis-angle (45)
float32[] right_hand_pose    # axis-angle (45)
float32[] jaw_pose           # axis-angle (3)
float32[] expression         # (10)
float32[3] transl            # pelvis translation in camera frame, meters
geometry_msgs/Point[] joints # 3D joints in camera frame, meters, SMPL-X joint order (127)
