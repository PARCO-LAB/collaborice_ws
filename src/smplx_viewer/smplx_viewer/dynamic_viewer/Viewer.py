from pyray import Vector2, Vector3, Color, Rectangle
from raylib import *
import os
import numpy as np
import cffi
import cv2

from .utils import *
from .Camera import Camera
from .ShadowLight import *
from .GBuffer import *

# import DataLoader
from .SceneSphere import SceneSphere
from .SceneSkeleton import SceneSkeleton
from .SceneSMPL import SceneSMPL
from .SceneText import SceneText

ffi = cffi.FFI()

# Ottieni il percorso assoluto della cartella del pacchetto
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

class Viewer:
    def __init__(
        self,
        width=1280,
        height=720,
        title=b"Dynamic Entities Viewer",
        target_fps=30,
        record_video=False,
        video_path='test.mp4',
        z_up=False,
        hidden_window=False,
        camera_target=None,
        camera_distance=4.0,
        camera_azimuth=0.0,
        camera_altitude=0.4,
        camera_fovy=45.0,
        show_floor=True,
        show_camera_info=False,
        fullscreen=False,
    ):
        self.screenWidth = width
        self.screenHeight = height
        self.is_recording = record_video
        self.animation_frame = 0
        self.z_up = z_up  # Flag per gestire il sistema di coordinate Z-up
        self.show_floor = show_floor
        
        # Init Window
        window_flags = FLAG_VSYNC_HINT
        if hidden_window:
            window_flags |= FLAG_WINDOW_HIDDEN
        SetConfigFlags(window_flags)
        InitWindow(self.screenWidth, self.screenHeight, title)
        SetTargetFPS(target_fps)
        # ESC leaves the full screen first, and only closes the viewer when windowed (see _handle_fullscreen_keys)
        SetExitKey(KEY_NULL)
        self._quit = False

        # Inizializzazione Shaders
        self._init_shaders()
        
        # Inizializzazione Ambiente (Ground)
        self.groundMesh = GenMeshPlane(20.0, 20.0, 10, 10)
        self.groundModel = LoadModelFromMesh(self.groundMesh)
        self.groundPosition = Vector3(0.0, -0.01, 0.0)

        # Liste di gestione dinamica scena
        self.active_SMPL = []
        self.active_spheres = []
        self.active_nimbles = []
        self.active_skeletons = []
        self.active_grfs = []
        self.active_texts = []

        # Setup Camera
        self.camera_target = camera_target if camera_target is not None else Vector3(0.4, 0.5, 0.0)
        self.camera = Camera(
            target=self.camera_target,
            distance=camera_distance,
            azimuth=camera_azimuth,
            altitude=camera_altitude,
            fovy=camera_fovy,
        )
        self.camera_info_text = None
        if show_camera_info:
            self.enable_camera_info()
        rlSetClipPlanes(0.1, 50.0) 
        
        # Setup Luci e Ombre
        self.lightDir = Vector3Normalize(Vector3(0.35, -1.0, -0.35))
        self.shadowLight = ShadowLight()
        self.shadowLight.width = 12.0
        self.shadowLight.height = 12.0
        self.shadowLight.near = 0.1
        self.shadowLight.far = 15.0
        
        self.shadowWidth = 2048 
        self.shadowHeight = 2048
        self.shadowInvResolution = Vector2(1.0 / self.shadowWidth, 1.0 / self.shadowHeight)
        self.shadowMap = LoadShadowMap(self.shadowWidth, self.shadowHeight)    
        
        # Inizializzazione Buffer
        self._load_buffers()
        
        if fullscreen and not hidden_window:
            self.set_fullscreen(True)  # the buffers follow the new size at the first render()

        # Video Writer
        if self.is_recording:
            print("Inizializzazione VideoWriter...")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
            self.video_writer = cv2.VideoWriter(video_path, fourcc, float(target_fps), (self.screenWidth, self.screenHeight))

    # --- FULL SCREEN ---
    def is_fullscreen(self):
        return bool(IsWindowState(FLAG_BORDERLESS_WINDOWED_MODE))

    def set_fullscreen(self, enable):
        """Borderless full screen on the current monitor (no video mode change). F11 / Alt+Enter toggle it.
        Ignored while recording: the video has a fixed frame size."""
        if self.is_recording:
            print("[Warning] Full screen is disabled while recording a video.")
            return
        if bool(enable) != self.is_fullscreen():
            ToggleBorderlessWindowed()

    def _handle_fullscreen_keys(self):
        if IsKeyPressed(KEY_F11) or (IsKeyDown(KEY_LEFT_ALT) and IsKeyPressed(KEY_ENTER)):
            self.set_fullscreen(not self.is_fullscreen())
        elif IsKeyPressed(KEY_ESCAPE):
            if self.is_fullscreen():
                self.set_fullscreen(False)
            else:
                self._quit = True

    def _load_buffers(self):
        self.gbuffer = LoadGBuffer(self.screenWidth, self.screenHeight)
        self.lighted = LoadRenderTexture(self.screenWidth, self.screenHeight)
        self.ssaoFront = LoadRenderTexture(self.screenWidth, self.screenHeight)
        self.ssaoBack = LoadRenderTexture(self.screenWidth, self.screenHeight)
        self.finalOutput = LoadRenderTexture(self.screenWidth, self.screenHeight)

    def _unload_buffers(self):
        UnloadRenderTexture(self.lighted)
        UnloadRenderTexture(self.ssaoBack)
        UnloadRenderTexture(self.ssaoFront)
        UnloadGBuffer(self.gbuffer)
        UnloadRenderTexture(self.finalOutput)

    def _sync_buffers_to_window(self):
        """Recreates the screen-sized render targets when the window size changed (full screen on/off)."""
        w, h = GetScreenWidth(), GetScreenHeight()
        if self.is_recording or w <= 0 or h <= 0 or (w, h) == (self.screenWidth, self.screenHeight):
            return
        self._unload_buffers()
        self.screenWidth, self.screenHeight = w, h
        self._load_buffers()

    def _get_res_path(self, filename):
        """Costruisce il percorso assoluto per le risorse e lo codifica in bytes per raylib."""
        path = os.path.join(MODULE_DIR, "resources", filename)
        return path.encode('utf-8')

    def _init_shaders(self):
        """Carica gli shader e mappa le location in modo sicuro usando path assoluti."""
        # Shadow
        self.shadowShader = LoadShader(self._get_res_path("shadow.vs"), self._get_res_path("shadow.fs"))
        self.shadowLocs = {
            "lightClipNear": GetShaderLocation(self.shadowShader, b"lightClipNear"),
            "lightClipFar": GetShaderLocation(self.shadowShader, b"lightClipFar")
        }

        # Basic
        self.basicShader = LoadShader(self._get_res_path("basic.vs"), self._get_res_path("basic.fs"))
        self.basicLocs = {
            "specularity": GetShaderLocation(self.basicShader, b"specularity"),
            "glossiness": GetShaderLocation(self.basicShader, b"glossiness"),
            "camClipNear": GetShaderLocation(self.basicShader, b"camClipNear"),
            "camClipFar": GetShaderLocation(self.basicShader, b"camClipFar")
        }
        
        # Lighting
        self.lightingShader = LoadShader(self._get_res_path("post.vs"), self._get_res_path("lighting.fs"))
        self.lightingLocs = {
            "gbufferColor": GetShaderLocation(self.lightingShader, b"gbufferColor"),
            "gbufferNormal": GetShaderLocation(self.lightingShader, b"gbufferNormal"),
            "gbufferDepth": GetShaderLocation(self.lightingShader, b"gbufferDepth"),
            "ssao": GetShaderLocation(self.lightingShader, b"ssao"),
            "camPos": GetShaderLocation(self.lightingShader, b"camPos"),
            "camInvViewProj": GetShaderLocation(self.lightingShader, b"camInvViewProj"),
            "lightDir": GetShaderLocation(self.lightingShader, b"lightDir"),
            "sunColor": GetShaderLocation(self.lightingShader, b"sunColor"),
            "sunStrength": GetShaderLocation(self.lightingShader, b"sunStrength"),
            "skyColor": GetShaderLocation(self.lightingShader, b"skyColor"),
            "skyStrength": GetShaderLocation(self.lightingShader, b"skyStrength"),
            "groundStrength": GetShaderLocation(self.lightingShader, b"groundStrength"),
            "ambientStrength": GetShaderLocation(self.lightingShader, b"ambientStrength"),
            "exposure": GetShaderLocation(self.lightingShader, b"exposure"),
            "camClipNear": GetShaderLocation(self.lightingShader, b"camClipNear"),
            "camClipFar": GetShaderLocation(self.lightingShader, b"camClipFar")
        }
        
        # SSAO
        self.ssaoShader = LoadShader(self._get_res_path("post.vs"), self._get_res_path("ssao.fs"))
        self.ssaoLocs = {
            "gbufferNormal": GetShaderLocation(self.ssaoShader, b"gbufferNormal"),
            "gbufferDepth": GetShaderLocation(self.ssaoShader, b"gbufferDepth"),
            "camView": GetShaderLocation(self.ssaoShader, b"camView"),
            "camProj": GetShaderLocation(self.ssaoShader, b"camProj"),
            "camInvProj": GetShaderLocation(self.ssaoShader, b"camInvProj"),
            "camInvViewProj": GetShaderLocation(self.ssaoShader, b"camInvViewProj"),
            "lightViewProj": GetShaderLocation(self.ssaoShader, b"lightViewProj"),
            "shadowMap": GetShaderLocation(self.ssaoShader, b"shadowMap"),
            "shadowInvResolution": GetShaderLocation(self.ssaoShader, b"shadowInvResolution"),
            "camClipNear": GetShaderLocation(self.ssaoShader, b"camClipNear"),
            "camClipFar": GetShaderLocation(self.ssaoShader, b"camClipFar"),
            "lightClipNear": GetShaderLocation(self.ssaoShader, b"lightClipNear"),
            "lightClipFar": GetShaderLocation(self.ssaoShader, b"lightClipFar"),
            "lightDir": GetShaderLocation(self.ssaoShader, b"lightDir")
        }
        
        # Blur
        self.blurShader = LoadShader(self._get_res_path("post.vs"), self._get_res_path("blur.fs"))
        self.blurLocs = {
            "gbufferNormal": GetShaderLocation(self.blurShader, b"gbufferNormal"),
            "gbufferDepth": GetShaderLocation(self.blurShader, b"gbufferDepth"),
            "inputTexture": GetShaderLocation(self.blurShader, b"inputTexture"),
            "camInvProj": GetShaderLocation(self.blurShader, b"camInvProj"),
            "camClipNear": GetShaderLocation(self.blurShader, b"camClipNear"),
            "camClipFar": GetShaderLocation(self.blurShader, b"camClipFar"),
            "invTextureResolution": GetShaderLocation(self.blurShader, b"invTextureResolution"),
            "blurDirection": GetShaderLocation(self.blurShader, b"blurDirection")
        }

        # FXAA
        self.fxaaShader = LoadShader(self._get_res_path("post.vs"), self._get_res_path("fxaa.fs"))
        self.fxaaLocs = {
            "inputTexture": GetShaderLocation(self.fxaaShader, b"inputTexture"),
            "invTextureResolution": GetShaderLocation(self.fxaaShader, b"invTextureResolution")
        }

    # --- METODI DI GESTIONE ENTITÀ ---
    def add_entity(self, entity):
        """Aggiunge un'entità alla scena smistandola nella lista corretta."""
        if isinstance(entity, SceneSMPL):
            self.active_SMPL.append(entity)
        elif isinstance(entity, SceneSphere):
            self.active_spheres.append(entity)
        elif isinstance(entity, SceneSkeleton):
            self.active_skeletons.append(entity)
        elif isinstance(entity, SceneText):
            self.active_texts.append(entity)
        else:
            print(f"[Warning] Tipo entità non supportato: {type(entity)}")

    def remove_entity(self, entity):
        """Rimuove un'entità dalla scena."""
        try:
            if isinstance(entity, SceneSMPL):
                self.active_SMPL.remove(entity)
            elif isinstance(entity, SceneSphere):
                self.active_spheres.remove(entity)
            elif isinstance(entity, SceneSkeleton):
                self.active_skeletons.remove(entity)
            elif isinstance(entity, SceneText):
                self.active_texts.remove(entity)
        except ValueError:
            print(f"[Warning] L'entità non è presente nella lista.")

    def is_running(self):
        """Verifica se la finestra è ancora aperta."""
        return not (self._quit or WindowShouldClose())

    def enable_camera_info(self, x=10, y=10, font_size=20, color=BLACK):
        if self.camera_info_text is None:
            self.camera_info_text = SceneText("", x, y, font_size, color)
            self.add_entity(self.camera_info_text)
        self.camera_info_text.active = True

    def disable_camera_info(self):
        if self.camera_info_text is not None:
            self.camera_info_text.active = False

    def _update_camera_info(self):
        if self.camera_info_text is None or not self.camera_info_text.active:
            return
        target = self.camera.cam3d.target
        self.camera_info_text.update(
            "camera_target=Vector3(%.3f, %.3f, %.3f)\n"
            "camera_distance=%.3f\n"
            "camera_azimuth=%.3f\n"
            "camera_altitude=%.3f\n"
            "camera_fovy=%.1f"
            % (target.x, target.y, target.z, self.camera.distance,
               self.camera.azimuth, self.camera.altitude, self.camera.cam3d.fovy)
        )

    # --- LOGICA DI RENDERING PRINCIPALE ---
    def render(self):
        """Esegue un singolo frame del loop di rendering."""
        self.animation_frame += 1
        self._handle_fullscreen_keys()
        self._sync_buffers_to_window()

        # Aggiornamento Camera dinamica
        self.shadowLight.target = Vector3(0, 0.0, 0)
        self.shadowLight.position = Vector3Add(self.shadowLight.target, Vector3Scale(self.lightDir, -5.0))

        dx = GetMouseDelta().x if IsKeyDown(KEY_LEFT_CONTROL) and IsMouseButtonDown(0) else 0.0
        dy = GetMouseDelta().y if IsKeyDown(KEY_LEFT_CONTROL) and IsMouseButtonDown(0) else 0.0
        rx = GetMouseDelta().x if IsKeyDown(KEY_LEFT_CONTROL) and IsMouseButtonDown(1) else 0.0
        ry = GetMouseDelta().y if IsKeyDown(KEY_LEFT_CONTROL) and IsMouseButtonDown(1) else 0.0
        
        self.camera.update(self.camera_target, dx, dy, rx, ry, GetMouseWheelMove(), GetFrameTime())
        self._update_camera_info()
        
        rlDisableColorBlend()
        BeginDrawing()
        
        # --- PASS 1: SHADOW MAP ---
        BeginShadowMap(self.shadowMap, self.shadowLight)  
        
        lightClipNear = rlGetCullDistanceNear()
        lightClipFar = rlGetCullDistanceFar()
        lightClipNearPtr = ffi.new("float*", lightClipNear)
        lightClipFarPtr = ffi.new("float*", lightClipFar)
        
        SetShaderValue(self.shadowShader, self.shadowLocs["lightClipNear"], lightClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.shadowShader, self.shadowLocs["lightClipFar"], lightClipFarPtr, SHADER_UNIFORM_FLOAT)
        
        if self.show_floor:
            self.groundModel.materials[0].shader = self.shadowShader
            DrawModel(self.groundModel, self.groundPosition, 1.0, WHITE)
        
        # Applica trasformazione Z-up -> Y-up per le entità dinamiche
        if self.z_up:
            rlPushMatrix()
            rlRotatef(-90.0, 1.0, 0.0, 0.0)

        for subj in self.active_SMPL:
            if not subj.is_transparent():
                subj.draw_shadow(self.shadowShader)
        for sph in self.active_spheres: sph.draw_shadow(self.shadowShader)
        for ske in self.active_skeletons: ske.draw_shadow(self.shadowShader)
        for nmb in self.active_nimbles: nmb.draw_shadow(self.shadowShader)
        for grf in self.active_grfs: grf.draw_shadow(self.shadowShader)
        
        if self.z_up:
            rlPopMatrix()
            
        EndShadowMap()
        
        # --- PASS 2: GBUFFER ---
        BeginGBuffer(self.gbuffer, self.camera.cam3d)
        
        camView = rlGetMatrixModelview()
        camProj = rlGetMatrixProjection()
        camInvProj = MatrixInvert(camProj)
        camInvViewProj = MatrixInvert(MatrixMultiply(camView, camProj))
        camClipNear = rlGetCullDistanceNear()
        camClipFar = rlGetCullDistanceFar()

        camClipNearPtr = ffi.new("float*", camClipNear)
        camClipFarPtr = ffi.new("float*", camClipFar)

        specularityPtr = ffi.new('float*', 0.5)
        glossinessPtr = ffi.new('float*', 5.0)
        
        SetShaderValue(self.basicShader, self.basicLocs["specularity"], specularityPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.basicShader, self.basicLocs["glossiness"], glossinessPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.basicShader, self.basicLocs["camClipNear"], camClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.basicShader, self.basicLocs["camClipFar"], camClipFarPtr, SHADER_UNIFORM_FLOAT)
        
        if self.show_floor:
            self.groundModel.materials[0].shader = self.basicShader
            DrawModel(self.groundModel, self.groundPosition, 1.0, Color(190, 190, 190, 255))

        # Applica trasformazione Z-up -> Y-up per le entità dinamiche
        if self.z_up:
            rlPushMatrix()
            rlRotatef(-90.0, 1.0, 0.0, 0.0)

        for subj in self.active_SMPL:
            if not subj.is_transparent():
                subj.draw_gbuffer(self.basicShader)
        for sph in self.active_spheres: sph.draw_gbuffer(self.basicShader)
        for ske in self.active_skeletons: ske.draw_gbuffer(self.basicShader)
        for nmb in self.active_nimbles: nmb.draw_gbuffer(self.basicShader)
        for grf in self.active_grfs: grf.draw_gbuffer(self.basicShader)

        if self.z_up:
            rlPopMatrix()

        EndGBuffer(self.screenWidth, self.screenHeight)
        
        # --- PASS 3: SSAO ---
        BeginTextureMode(self.ssaoFront)
        BeginShaderMode(self.ssaoShader)
        lightViewProj = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection())
        
        SetShaderValueTexture(self.ssaoShader, self.ssaoLocs["gbufferNormal"], self.gbuffer.normal)
        SetShaderValueTexture(self.ssaoShader, self.ssaoLocs["gbufferDepth"], self.gbuffer.depth)
        SetShaderValueMatrix(self.ssaoShader, self.ssaoLocs["camView"], camView)
        SetShaderValueMatrix(self.ssaoShader, self.ssaoLocs["camProj"], camProj)
        SetShaderValueMatrix(self.ssaoShader, self.ssaoLocs["camInvProj"], camInvProj)
        SetShaderValueMatrix(self.ssaoShader, self.ssaoLocs["camInvViewProj"], camInvViewProj)
        SetShaderValueMatrix(self.ssaoShader, self.ssaoLocs["lightViewProj"], lightViewProj)
        SetShaderValueShadowMap(self.ssaoShader, self.ssaoLocs["shadowMap"], self.shadowMap)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["shadowInvResolution"], ffi.addressof(self.shadowInvResolution), SHADER_UNIFORM_VEC2)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["camClipNear"], camClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["camClipFar"], camClipFarPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["lightClipNear"], lightClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["lightClipFar"], lightClipFarPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.ssaoShader, self.ssaoLocs["lightDir"], ffi.addressof(self.lightDir), SHADER_UNIFORM_VEC3)
        ClearBackground(WHITE)
        DrawTextureRec(self.ssaoFront.texture, Rectangle(0, 0, self.ssaoFront.texture.width, -self.ssaoFront.texture.height), Vector2(0.0, 0.0), WHITE)
        EndShaderMode()
        EndTextureMode()
        
        # --- PASS 4 & 5: BLUR ---
        BeginTextureMode(self.ssaoBack)
        BeginShaderMode(self.blurShader)
        blurDirection = Vector2(1.0, 0.0)
        blurInvTextureResolution = Vector2(1.0 / self.ssaoFront.texture.width, 1.0 / self.ssaoFront.texture.height)
        SetShaderValueTexture(self.blurShader, self.blurLocs["gbufferNormal"], self.gbuffer.normal)
        SetShaderValueTexture(self.blurShader, self.blurLocs["gbufferDepth"], self.gbuffer.depth)
        SetShaderValueTexture(self.blurShader, self.blurLocs["inputTexture"], self.ssaoFront.texture)
        SetShaderValueMatrix(self.blurShader, self.blurLocs["camInvProj"], camInvProj)
        SetShaderValue(self.blurShader, self.blurLocs["camClipNear"], camClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.blurShader, self.blurLocs["camClipFar"], camClipFarPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.blurShader, self.blurLocs["invTextureResolution"], ffi.addressof(blurInvTextureResolution), SHADER_UNIFORM_VEC2)
        SetShaderValue(self.blurShader, self.blurLocs["blurDirection"], ffi.addressof(blurDirection), SHADER_UNIFORM_VEC2)
        DrawTextureRec(self.ssaoBack.texture, Rectangle(0, 0, self.ssaoBack.texture.width, -self.ssaoBack.texture.height), Vector2(0, 0), WHITE)
        EndShaderMode()
        EndTextureMode()
    
        BeginTextureMode(self.ssaoFront)
        BeginShaderMode(self.blurShader)
        blurDirection = Vector2(0.0, 1.0)
        SetShaderValueTexture(self.blurShader, self.blurLocs["inputTexture"], self.ssaoBack.texture)
        SetShaderValue(self.blurShader, self.blurLocs["blurDirection"], ffi.addressof(blurDirection), SHADER_UNIFORM_VEC2)
        DrawTextureRec(self.ssaoFront.texture, Rectangle(0, 0, self.ssaoFront.texture.width, -self.ssaoFront.texture.height), Vector2(0, 0), WHITE)
        EndShaderMode()
        EndTextureMode()
    
        # --- PASS 6: LIGHTING ---
        BeginTextureMode(self.lighted)
        BeginShaderMode(self.lightingShader)
        sunColor = Vector3(253.0 / 255.0, 255.0 / 255.0, 232.0 / 255.0)
        sunStrengthPtr = ffi.new('float*', 0.25)
        skyColor = Vector3(174.0 / 255.0, 183.0 / 255.0, 190.0 / 255.0)
        skyStrengthPtr = ffi.new('float*', 0.15)
        groundStrengthPtr = ffi.new('float*', 0.1)
        ambientStrengthPtr = ffi.new('float*', 1)
        exposurePtr = ffi.new('float*', 0.9)
        
        SetShaderValueTexture(self.lightingShader, self.lightingLocs["gbufferColor"], self.gbuffer.color)
        SetShaderValueTexture(self.lightingShader, self.lightingLocs["gbufferNormal"], self.gbuffer.normal)
        SetShaderValueTexture(self.lightingShader, self.lightingLocs["gbufferDepth"], self.gbuffer.depth)
        SetShaderValueTexture(self.lightingShader, self.lightingLocs["ssao"], self.ssaoFront.texture)
        SetShaderValue(self.lightingShader, self.lightingLocs["camPos"], ffi.addressof(self.camera.cam3d.position), SHADER_UNIFORM_VEC3)
        SetShaderValueMatrix(self.lightingShader, self.lightingLocs["camInvViewProj"], camInvViewProj)
        SetShaderValue(self.lightingShader, self.lightingLocs["lightDir"], ffi.addressof(self.lightDir), SHADER_UNIFORM_VEC3)
        SetShaderValue(self.lightingShader, self.lightingLocs["sunColor"], ffi.addressof(sunColor), SHADER_UNIFORM_VEC3)
        SetShaderValue(self.lightingShader, self.lightingLocs["sunStrength"], sunStrengthPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["skyColor"], ffi.addressof(skyColor), SHADER_UNIFORM_VEC3)
        SetShaderValue(self.lightingShader, self.lightingLocs["skyStrength"], skyStrengthPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["groundStrength"], groundStrengthPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["ambientStrength"], ambientStrengthPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["exposure"], exposurePtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["camClipNear"], camClipNearPtr, SHADER_UNIFORM_FLOAT)
        SetShaderValue(self.lightingShader, self.lightingLocs["camClipFar"], camClipFarPtr, SHADER_UNIFORM_FLOAT)
        
        ClearBackground(RAYWHITE)
        DrawTextureRec(self.gbuffer.color, Rectangle(0, 0, self.gbuffer.color.width, -self.gbuffer.color.height), Vector2(0, 0), WHITE)
        EndShaderMode()        
        EndTextureMode()

        # --- PASS 7: FXAA ---
        BeginTextureMode(self.finalOutput) 
        BeginShaderMode(self.fxaaShader)
        fxaaInvTextureResolution = Vector2(1.0 / self.lighted.texture.width, 1.0 / self.lighted.texture.height)
        SetShaderValueTexture(self.fxaaShader, self.fxaaLocs["inputTexture"], self.lighted.texture)
        SetShaderValue(self.fxaaShader, self.fxaaLocs["invTextureResolution"], ffi.addressof(fxaaInvTextureResolution), SHADER_UNIFORM_VEC2)
        DrawTextureRec(self.lighted.texture, Rectangle(0, 0, self.lighted.texture.width, -self.lighted.texture.height), Vector2(0, 0), WHITE)
        EndShaderMode()

        transparent_smpl = [subj for subj in self.active_SMPL if subj.is_transparent()]
        if transparent_smpl:
            rlEnableColorBlend()
            BeginBlendMode(BLEND_ALPHA)
            BeginMode3D(self.camera.cam3d)
            rlDisableDepthTest()
            rlDisableDepthMask()
            rlDisableBackfaceCulling()
            if self.z_up:
                rlPushMatrix()
                rlRotatef(-90.0, 1.0, 0.0, 0.0)
            for subj in transparent_smpl:
                subj.draw_forward()
            if self.z_up:
                rlPopMatrix()
            EndMode3D()
            rlEnableBackfaceCulling()
            rlEnableDepthMask()
            rlEnableDepthTest()
            EndBlendMode()
        
        rlDrawRenderBatchActive()
        if self.active_texts or self.active_nimbles:
            rlEnableColorBlend()
        if self.active_texts:
            for text in self.active_texts:
                text.draw()
        for nmb in self.active_nimbles:
            nmb.draw_label(self.camera.cam3d, self.z_up)
        
        EndTextureMode()
        rlDisableColorBlend()
        DrawTextureRec(self.finalOutput.texture, Rectangle(0, 0, self.finalOutput.texture.width, -self.finalOutput.texture.height), Vector2(0, 0), WHITE)

        # Registrazione Frame
        self._record_frame()
        
        EndDrawing()

    def _record_frame(self):
        """Salva il frame renderizzato nel file video."""
        if not self.is_recording:
            return

        image = LoadImageFromTexture(self.finalOutput.texture)
        ImageFormat(ffi.addressof(image), PIXELFORMAT_UNCOMPRESSED_R8G8B8)
        
        ptr = ffi.cast("uint8_t *", image.data)
        buffer_size = self.screenWidth * self.screenHeight * 3
        buf = ffi.buffer(ptr, buffer_size)
        
        frame_rgb = np.frombuffer(buf, dtype=np.uint8).reshape((self.screenHeight, self.screenWidth, 3))
        frame_rgb = np.flipud(frame_rgb)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        
        self.video_writer.write(frame_bgr)
        UnloadImage(image)

    def close(self):
        """Libera la memoria e chiude in sicurezza l'applicativo."""
        if self.is_recording:
            self.video_writer.release()
            print("Video salvato con successo.")

        self._unload_buffers()
        UnloadShadowMap(self.shadowMap)
        
        [sph.unload() for sph in self.active_spheres]
        [ske.unload() for ske in self.active_skeletons]
        [nmb.unload() for nmb in self.active_nimbles]
        [grf.unload() for grf in self.active_grfs]
        [txt.unload() for txt in self.active_texts]
        [smp.unload() for smp in self.active_SMPL]
            
        UnloadModel(self.groundModel)
        
        UnloadShader(self.fxaaShader)    
        UnloadShader(self.blurShader)    
        UnloadShader(self.ssaoShader) 
        UnloadShader(self.lightingShader)    
        UnloadShader(self.basicShader)
        UnloadShader(self.shadowShader)
        
        CloseWindow()
