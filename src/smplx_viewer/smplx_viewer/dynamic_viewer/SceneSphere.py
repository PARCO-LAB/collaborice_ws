from pyray import (
    Vector2, Vector3, Vector4, Transform, Matrix, Camera3D, 
    Color, Rectangle, Model, Mesh, Texture, RenderTexture)
from raylib import *
import numpy as np

def _resolve_color(color):
    if not isinstance(color, str):
        return color

    hex_color = color.lstrip("#")
    if len(hex_color) != 6:
        raise ValueError(f"Colore esadecimale non valido: {color}")
    return Color(int(hex_color[0:2], 16), int(hex_color[2:4], 16),
                 int(hex_color[4:6], 16), 255)

class SceneSphere:
    def __init__(self, radius, color, unitSphereModel=None):
        self.pos = Vector3(0.0, 0.0, 0.0)
        self.radius = radius
        self.color = _resolve_color(color)
        if unitSphereModel is None:
            unitSphereMesh = GenMeshSphere(1.0, 16, 16)
            unitSphereModel = LoadModelFromMesh(unitSphereMesh)
        self.model = unitSphereModel
        self.active = True
        
    def update(self, new_pos, color=None):
        # if isinstance(new_pos,Vector3):
        if type(new_pos) == Vector3:
            self.pos = new_pos
        elif isinstance(new_pos,np.ndarray) or isinstance(new_pos,list):
            self.pos = Vector3(new_pos[0], new_pos[1], new_pos[2])
        if color is not None:
            self.color = _resolve_color(color)

    def draw_shadow(self, shader):
        if not self.active: return
        self.model.materials[0].shader = shader
        DrawModel(self.model, self.pos, self.radius, WHITE)
        
    def draw_gbuffer(self, shader):
        if not self.active: return
        self.model.materials[0].shader = shader
        DrawModel(self.model, self.pos, self.radius, self.color)

    def unload(self):
        UnloadModel(self.model)
