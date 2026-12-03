"""Subset of COMETH-viewer's `dynamic_viewer` (MIT, see LICENSE): SMPL/SMPL-X, skeletons, spheres, text.

Vendored without SceneNimble/SceneGRF so that nimblephysics is not needed. The only local change is in
Viewer.py (Nimble/GRF entity types and the __main__ demo removed); the empty active_nimbles/active_grfs
lists are kept so the render loop is unchanged.
"""
from .Viewer import Viewer
from .SceneSphere import SceneSphere
from .SceneSkeleton import SceneSkeleton
from .SceneSMPL import SceneSMPL
from .SceneText import SceneText
