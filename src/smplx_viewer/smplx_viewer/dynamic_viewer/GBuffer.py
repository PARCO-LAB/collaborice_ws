from raylib import *
from pyray import ( Texture )

class GBuffer:
    def __init__(self):
        self.id = 0              
        self.color = Texture()   
        self.normal = Texture()  
        self.depth = Texture()   

def LoadGBuffer(width, height):
    target = GBuffer()
    target.id = rlLoadFramebuffer()
    rlEnableFramebuffer(target.id)
    target.color.id = rlLoadTexture(ffi.NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8, 1)
    target.color.width = width; target.color.height = height; target.color.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8; target.color.mipmaps = 1
    rlFramebufferAttach(target.id, target.color.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0)
    target.normal.id = rlLoadTexture(ffi.NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1)
    target.normal.width = width; target.normal.height = height; target.normal.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16; target.normal.mipmaps = 1
    rlFramebufferAttach(target.id, target.normal.id, RL_ATTACHMENT_COLOR_CHANNEL1, RL_ATTACHMENT_TEXTURE2D, 0)
    target.depth.id = rlLoadTextureDepth(width, height, False)
    target.depth.width = width; target.depth.height = height; target.depth.format = 19; target.depth.mipmaps = 1
    rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0)
    rlDisableFramebuffer()
    return target

def UnloadGBuffer(target):
    if target.id > 0: rlUnloadFramebuffer(target.id)

def BeginGBuffer(target, camera):
    rlDrawRenderBatchActive()       
    rlEnableFramebuffer(target.id)  
    rlActiveDrawBuffers(2) 
    rlViewport(0, 0, target.color.width, target.color.height)
    ClearBackground(BLACK)
    BeginMode3D(camera)

def EndGBuffer(windowWidth, windowHeight):
    rlDrawRenderBatchActive()       
    EndMode3D()                     
    rlActiveDrawBuffers(1) 
    rlDisableFramebuffer()