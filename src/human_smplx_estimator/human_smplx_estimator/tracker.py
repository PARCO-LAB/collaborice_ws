"""Minimal multi-person tracker on the pelvis position (camera frame), stable integer ids."""
import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, track_id, pelvis):
        self.id = track_id
        self.pelvis = np.asarray(pelvis)
        self.missed = 0
        self.state = {}  # free per-track storage for the nodes


class Tracker:
    def __init__(self, max_dist=0.6, max_missed=30):
        self.max_dist, self.max_missed = max_dist, max_missed
        self.tracks, self.next_id = [], 0

    def update(self, pelvises):
        """Returns one Track per detection (same order); creates tracks, ages and drops unmatched ones."""
        n_t, n_d = len(self.tracks), len(pelvises)
        assigned = [None] * n_d
        if n_t and n_d:
            cost = np.linalg.norm(np.array([t.pelvis for t in self.tracks])[:, None] - np.array(pelvises)[None], axis=2)
            for r, c in zip(*linear_sum_assignment(cost)):
                if cost[r, c] <= self.max_dist:
                    assigned[c] = self.tracks[r]
        used = {id(t) for t in assigned if t is not None}
        for t in self.tracks:
            if id(t) not in used:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        out = []
        for i, p in enumerate(pelvises):
            t = assigned[i]
            if t is None:
                t = Track(self.next_id, p)
                self.next_id += 1
                self.tracks.append(t)
            t.pelvis, t.missed = np.asarray(p), 0
            out.append(t)
        return out
