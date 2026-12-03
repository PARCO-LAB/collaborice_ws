from raylib import *
from pyray import Vector3, RenderTexture

class ShadowLight:
    def __init__(self):
        self.target = Vector3Zero()
        self.position = Vector3Zero()
        self.up = Vector3(0.0, 1.0, 0.0)
        self.width = 0
        self.height = 0
        self.near = 0.0
        self.far = 1.0

def LoadShadowMap(width, height):
    target = RenderTexture()
    target.id = rlLoadFramebuffer()
    target.texture.width = width
    target.texture.height = height
    rlEnableFramebuffer(target.id)
    target.depth.id = rlLoadTextureDepth(width, height, False)
    target.depth.width = width
    target.depth.height = height
    target.depth.format = 19       
    target.depth.mipmaps = 1
    rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0)
    rlDisableFramebuffer()
    return target

def UnloadShadowMap(target):
    if target.id > 0: rlUnloadFramebuffer(target.id)
        
def BeginShadowMap(target, shadowLight):
    BeginTextureMode(target)
    ClearBackground(WHITE)
    rlDrawRenderBatchActive()      
    rlMatrixMode(RL_PROJECTION)    
    rlPushMatrix()                 
    rlLoadIdentity()               
    rlOrtho(-shadowLight.width/2, shadowLight.width/2, -shadowLight.height/2, shadowLight.height/2, shadowLight.near, shadowLight.far)
    rlMatrixMode(RL_MODELVIEW)     
    rlLoadIdentity()               
    matView = MatrixLookAt(shadowLight.position, shadowLight.target, shadowLight.up)
    rlMultMatrixf(MatrixToFloatV(matView).v)      
    rlEnableDepthTest()            

def EndShadowMap():
    rlDrawRenderBatchActive()       
    rlMatrixMode(RL_PROJECTION)     
    rlPopMatrix()                   
    rlMatrixMode(RL_MODELVIEW)      
    rlLoadIdentity()                
    rlDisableDepthTest()            
    EndTextureMode()

def SetShaderValueShadowMap(shader, locIndex, target):
    if locIndex > -1:
        rlEnableShader(shader.id)
        slotPtr = ffi.new('int*'); slotPtr[0] = 10  
        rlActiveTextureSlot(slotPtr[0])
        rlEnableTexture(target.depth.id)
        rlSetUniform(locIndex, slotPtr, SHADER_UNIFORM_INT, 1)
