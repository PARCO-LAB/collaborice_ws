import os
from pathlib import Path


def find_multihmr():
    """Locate the Multi-HMR clone both from src/ and from a (non-symlink) install/ tree."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(here, 'multihmr')]
    for parent in Path(here).parents:
        candidates.append(str(parent / 'src' / 'human_smplx_estimator' /
                              'human_smplx_estimator' / 'multihmr'))
    return next((c for c in candidates if os.path.isdir(c)), candidates[0])


def find_wilor():
    """Locate the WiLoR clone (see README) from src/ or from a (non-symlink) install/ tree."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(here, 'wilor')]
    for parent in Path(here).parents:
        candidates.append(str(parent / 'src' / 'human_smplx_estimator' / 'human_smplx_estimator' / 'wilor'))
    return next((c for c in candidates if os.path.isdir(c)), candidates[0])
