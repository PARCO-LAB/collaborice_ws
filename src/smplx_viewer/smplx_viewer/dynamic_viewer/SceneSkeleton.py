from pyray import (
    Vector2, Vector3, Vector4, Transform, Matrix, Camera3D, 
    Color, Rectangle, Model, Mesh, Texture, RenderTexture)
from raylib import *
import math
import numpy as np

from .utils import *

smpl_kinematic_tree = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
coco_kinematic_tree = [-1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 11, 12, 13, 14]
body15_kinematic_tree = [-1, 0,0,1,3,4,1,6,7,2,9,10,2,12,13]

def draw_bone(model, start_pos, end_pos, radius, color):
    """Disegna un cilindro orientato tra due punti per formare un osso."""
    dx = end_pos.x - start_pos.x
    dy = end_pos.y - start_pos.y
    dz = end_pos.z - start_pos.z
    length = math.sqrt(dx*dx + dy*dy + dz*dz)
    if length < 0.001: 
        return
    cx = dz
    cy = 0.0
    cz = -dx
    axis_len = math.sqrt(cx*cx + cz*cz)  
    if axis_len < 0.001:
        # Se le giunture sono perfettamente allineate verticalmente
        axis = Vector3(1.0, 0.0, 0.0)
        angle = 0.0 if dy > 0 else 180.0
    else:
        axis = Vector3(cx/axis_len, 0.0, cz/axis_len)
        angle = math.acos(max(-1.0, min(1.0, dy / length))) * (180.0 / math.pi)   
    DrawModelEx(model, start_pos, axis, angle, Vector3(radius, length, radius), color)

class SceneSkeleton:
    def __init__(self, parents, color=BLACK, sphere_model=None, cylinder_model=None):
        self.joints = []
        self.bones = []
        self.parents = parents
        self.color = color
        
        if sphere_model is None:
            unitSphereMesh = GenMeshSphere(1.0, 16, 16)
            sphere_model = LoadModelFromMesh(unitSphereMesh)
        self.sphere_model = sphere_model

        if cylinder_model is None:
            cylinderMesh = GenMeshCylinder(1.0, 1.0, 16)
            cylinder_model = LoadModelFromMesh(cylinderMesh)
        self.cylinder_model = cylinder_model
        
        self.joint_radius = 0.035
        self.bone_radius = 0.03
        self.active = True
        self.id = None
        self.head = None
        
    def update(self, joints_array, id=None, offset_y=0.0):
        self.joints = []
        self.bones = []
        self.id = id
        self.head = None

        if joints_array is None:
            return

        joints_array = np.asarray(joints_array)
        if joints_array.ndim != 2 or joints_array.shape[1] < 3:
            return

        if len(joints_array) > 1:
            self.head = Vector3(
                float(joints_array[1, 0]),
                float(joints_array[1, 1]),
                float(joints_array[1, 2]),
            )  # In case of BODY15

        for i in range(len(self.parents)):
            if i < len(joints_array):
                x = float(joints_array[i, 0])
                y = float(joints_array[i, 1])
                z = float(joints_array[i, 2])
                
                # Se anche solo una coordinata è NaN, marchiamo la giuntura come mancante (None)
                if (math.isnan(x) or math.isnan(y) or math.isnan(z)) or np.all(joints_array[i] == 0):
                    self.joints.append(None)
                else:
                    self.joints.append(Vector3(x, y - offset_y, z))
            else:
                self.joints.append(None)
        
        for i, p in enumerate(self.parents):
            if p != -1 and i < len(self.joints) and p < len(self.joints):
                j_child = self.joints[i]
                j_parent = self.joints[p]
                if j_child is not None and j_parent is not None:
                    distance = np.linalg.norm(vec2np(j_child)-vec2np(j_parent))
                    if distance < .6 and distance > .001:
                        self.bones.append((j_parent,j_child))
                    else:
                        self.joints[p] = None
                
    def draw_shadow(self, shader):
        if not self.active or not self.joints: return
        self.sphere_model.materials[0].shader = shader
        self.cylinder_model.materials[0].shader = shader
        
        # Disegna le sfere solo per i joint validi
        for j in self.joints:
            if j is not None:
                DrawModel(self.sphere_model, j, self.joint_radius, BLACK)
                
        # Disegna le ossa solo se sia il figlio che il padre sono validi (non None)
        for b in self.bones:
            draw_bone(self.cylinder_model, b[0], b[1], self.bone_radius, BLACK)

    def draw_gbuffer(self, shader):
        if not self.active or not self.joints: return
        self.sphere_model.materials[0].shader = shader
        self.cylinder_model.materials[0].shader = shader
        
        for j in self.joints:
            if j is not None:
                DrawModel(self.sphere_model, j, self.joint_radius, self.color)
                
        for b in self.bones:
            draw_bone(self.cylinder_model, b[0], b[1], self.bone_radius, self.color)

    def unload(self):
        UnloadModel(self.cylinder_model)
        UnloadModel(self.sphere_model)
