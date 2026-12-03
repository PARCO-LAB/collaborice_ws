from pyray import Vector3, Matrix
from raylib import *
import numpy as np
import math

COLORS = {
    "gray": [LIGHTGRAY, GRAY, DARKGRAY,],
    "red": [RED, MAROON, PINK,],
    "green": [GREEN, LIME, DARKGREEN,],
    "blue": [BLUE, SKYBLUE, DARKBLUE,],
    "purple": [PURPLE, VIOLET, DARKPURPLE, MAGENTA,],
    "brown": [BROWN, BEIGE, DARKBROWN],
}


# Utility functions
def Vector3Zero():
    return Vector3(0.0, 0.0, 0.0)

def Clamp(value, min_val, max_val):
    return max(min_val, min(value, max_val))

def vec2np(vec: Vector3):
    return np.array([vec.x,vec.y,vec.z])

def Vector3Zero():
    v = ffi.new("Vector3 *")
    v.x = 0.0; v.y = 0.0; v.z = 0.0
    return v[0]

def Vector3Create(x, y, z):
    v = ffi.new("Vector3 *")
    v.x = float(x); v.y = float(y); v.z = float(z)
    return v[0]

def MatrixIdentity():
    m = ffi.new("Matrix *")
    m.m0 = 1.0; m.m5 = 1.0; m.m10 = 1.0; m.m15 = 1.0
    return m[0]

def MatrixTranslate(x, y, z):
    m = MatrixIdentity()
    m_ptr = ffi.new("Matrix *", m)
    m_ptr.m12 = x; m_ptr.m13 = y; m_ptr.m14 = z
    return m_ptr[0]

def MatrixRotateXYZ(angle_vec3):
    m_ptr = ffi.new("Matrix *")
    cx, sx = math.cos(angle_vec3.x), math.sin(angle_vec3.x)
    cy, sy = math.cos(angle_vec3.y), math.sin(angle_vec3.y)
    cz, sz = math.cos(angle_vec3.z), math.sin(angle_vec3.z)

    m_ptr.m0 = cz * cy
    m_ptr.m1 = (cz * sy * sx) - (sz * cx)
    m_ptr.m2 = (cz * sy * cx) + (sz * sx)
    m_ptr.m4 = sz * cy
    m_ptr.m5 = (sz * sy * sx) + (cz * cx)
    m_ptr.m6 = (sz * sy * cx) - (cz * sx)
    m_ptr.m8 = -sy
    m_ptr.m9 = cy * sx
    m_ptr.m10 = cy * cx
    m_ptr.m15 = 1.0
    return m_ptr[0]

def MatrixMultiply(left, right):
    res = ffi.new("Matrix *")
    res.m0 = left.m0*right.m0 + left.m4*right.m1 + left.m8*right.m2 + left.m12*right.m3
    res.m1 = left.m1*right.m0 + left.m5*right.m1 + left.m9*right.m2 + left.m13*right.m3
    res.m2 = left.m2*right.m0 + left.m6*right.m1 + left.m10*right.m2 + left.m14*right.m3
    res.m3 = left.m3*right.m0 + left.m7*right.m1 + left.m11*right.m2 + left.m15*right.m3
    res.m4 = left.m0*right.m4 + left.m4*right.m5 + left.m8*right.m6 + left.m12*right.m7
    res.m5 = left.m1*right.m4 + left.m5*right.m5 + left.m9*right.m6 + left.m13*right.m7
    res.m6 = left.m2*right.m4 + left.m6*right.m5 + left.m10*right.m6 + left.m14*right.m7
    res.m7 = left.m3*right.m4 + left.m7*right.m5 + left.m11*right.m6 + left.m15*right.m7
    res.m8 = left.m0*right.m8 + left.m4*right.m9 + left.m8*right.m10 + left.m12*right.m11
    res.m9 = left.m1*right.m8 + left.m5*right.m9 + left.m9*right.m10 + left.m13*right.m11
    res.m10 = left.m2*right.m8 + left.m6*right.m9 + left.m10*right.m10 + left.m14*right.m11
    res.m11 = left.m3*right.m8 + left.m7*right.m9 + left.m11*right.m10 + left.m15*right.m11
    res.m12 = left.m0*right.m12 + left.m4*right.m13 + left.m8*right.m14 + left.m12*right.m15
    res.m13 = left.m1*right.m12 + left.m5*right.m13 + left.m9*right.m14 + left.m13*right.m15
    res.m14 = left.m2*right.m12 + left.m6*right.m13 + left.m10*right.m14 + left.m14*right.m15
    res.m15 = left.m3*right.m12 + left.m7*right.m13 + left.m11*right.m14 + left.m15*right.m15
    return res[0]

def numpy_to_raylib_matrix(np_mat):
    """
    Converte una matrice NumPy 4x4 in una struct Matrix di Raylib.
    Raylib (OpenGL) si aspetta Column-Major (trasposta rispetto al default C).
    """
    m_flat = np_mat.T.flatten().astype(np.float32)
    mat = Matrix()
    mat.m0 = m_flat[0];  mat.m4 = m_flat[4];  mat.m8 = m_flat[8];   mat.m12 = m_flat[12]
    mat.m1 = m_flat[1];  mat.m5 = m_flat[5];  mat.m9 = m_flat[9];   mat.m13 = m_flat[13]
    mat.m2 = m_flat[2];  mat.m6 = m_flat[6];  mat.m10 = m_flat[10]; mat.m14 = m_flat[14]
    mat.m3 = m_flat[3];  mat.m7 = m_flat[7];  mat.m11 = m_flat[11]; mat.m15 = m_flat[15]
    return mat
