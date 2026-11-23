import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from human_smplx_estimator import arm_refine as ar, filters, amass, tracker


def test_one_euro_and_rotation_sign_continuity():
    f = filters.OneEuro(min_cutoff=1, beta=0)
    out = np.array([f(np.array([2.]), i / 60)[0] for i in range(120)])
    assert np.allclose(out, 2)
    rng = np.random.default_rng(2)
    f = filters.OneEuro(min_cutoff=1, beta=0)
    noisy = np.array([f(np.array([1 + rng.normal(0, .1)]), i / 60)[0] for i in range(300)])
    assert noisy.std() < .1 / 3
    low, high = filters.OneEuro(1, 0), filters.OneEuro(1, 10)
    ramp = np.linspace(0, 1, 120)
    lo = np.array([low(np.array([x]), i / 60)[0] for i, x in enumerate(ramp)])
    hi = np.array([high(np.array([x]), i / 60)[0] for i, x in enumerate(ramp)])
    assert 1 - hi[-1] < .05 and 1 - lo[-1] > 1 - hi[-1]
    seq = np.zeros((80, 1, 3)); seq[:, 0, 2] = np.linspace(2.8, 3.5, 80)
    rf = filters.RotationOneEuro(20, 1)
    got = np.array([rf(x, i / 60) for i, x in enumerate(seq)])
    assert got.shape == seq.shape
    # axis-angle has a representation jump at pi (the same rotation), so check continuity of the rotations themselves
    from scipy.spatial.transform import Rotation
    rots = Rotation.from_rotvec(got[:, 0])
    assert np.max((rots[:-1].inv() * rots[1:]).magnitude()) < .5


def test_lowpass_phase_noise_irregular_and_copy():
    n, fs = 600, 60
    t = np.arange(n) / fs
    x = np.zeros((n, 3)); x[:, 2] = np.sin(2*np.pi*.5*t)
    p, _ = filters.lowpass_poses(x, np.zeros((n, 3)), t, 8)
    fit = np.linalg.lstsq(np.c_[np.sin(2*np.pi*.5*t), np.cos(2*np.pi*.5*t), np.ones(n)], p[:, 2], rcond=None)[0]
    assert abs(fit[1]) < .02 and np.hypot(*fit[:2]) > .95
    rng = np.random.default_rng(4); noise = 0.02 * rng.normal(size=(n, 3))  # small angles: quaternion filtering ~ linear
    pf, _ = filters.lowpass_poses(noise, np.zeros_like(noise), t, 8)
    freq = np.fft.rfftfreq(n, 1/fs); spec = np.fft.rfft(noise[:, 0]); sf = np.fft.rfft(pf[:, 0])
    assert np.sum(abs(sf[freq > 15])**2) < .1 * np.sum(abs(spec[freq > 15])**2)
    keep = np.ones(n, bool); keep[::6][:10] = False
    ti = t[keep]; pi, _ = filters.lowpass_poses(x[keep], np.zeros((keep.sum(), 3)), ti, 8)
    assert len(pi) == keep.sum()
    copy, trans = filters.lowpass_poses(x, np.ones_like(x), t, 31)
    assert np.array_equal(copy, x) and np.array_equal(trans, np.ones_like(x)) and copy is not x
    d = {'poses': x, 'trans': np.ones_like(x), 'other': 4}
    assert len(filters.lowpass_npz(d, t, 31)['poses']) == n


def test_amass_transforms_and_layout():
    rng = np.random.default_rng(1); n = 20
    rv = rng.normal(size=(n, 3)) * 0.5; pel = rng.normal(size=(n, 3)); b = rng.normal(size=10)
    rest = lambda beta: np.array([0., -.3, .02]) + .01*np.asarray(beta)[:3]
    go, tr = amass.cam_to_amass(rv, pel, b, rest)
    rv2, pel2 = amass.amass_to_cam(go, tr, b, rest)
    assert np.allclose(rv2, rv, atol=1e-9) and np.allclose(pel2, pel, atol=1e-9)
    assert np.linalg.det(amass.R_CAM_TO_AMASS) == pytest.approx(1)
    assert np.allclose(amass.R_CAM_TO_AMASS @ [0, 1, 0], [0, 0, -1])
    poses = np.zeros((n, 165)); d = amass.amass_dict(poses, pel, b, 30)
    assert d['poses'].shape == (n, 165) and d['betas'].shape == (16,) and d['mocap_time_length'] == pytest.approx(n/30)
    assert set(('gender','surface_model_type','mocap_frame_rate','mocap_time_length','trans','poses','betas','num_betas','root_orient','pose_body','pose_hand','pose_jaw','pose_eye')) <= d.keys()
    assert np.array_equal(d['betas'][:10], b)
    assembled = amass.assemble_poses(np.zeros((n,3)), np.zeros((n,63)), np.zeros((n,3)), np.zeros((n,90)))
    assert assembled.shape == (n,165)


def test_pelvis_rest_model_arrays():
    path = Path(__file__).resolve().parents[1] / 'human_smplx_estimator/multihmr/models/smplx/SMPLX_NEUTRAL.npz'
    if not path.exists(): pytest.skip('SMPL-X neutral model file unavailable')
    data = np.load(path, allow_pickle=True); reg = data['J_regressor']; reg = reg.item() if reg.dtype == object else reg
    w = np.asarray(reg[0].todense() if hasattr(reg[0], 'todense') else reg[0]).reshape(-1)
    pr = amass.PelvisRest(path); beta = np.random.default_rng(8).normal(size=16)
    dirs = np.einsum('v,vck->ck', w, data['shapedirs'][:, :, :16])
    assert np.allclose(pr(beta), w @ data['v_template'] + dirs @ beta, atol=1e-10)


def test_tracker_ids_and_expiry():
    tr = tracker.Tracker(max_dist=.5, max_missed=2)
    a, b = tr.update([[0,0,1], [3,0,1]])
    ids = (a.id, b.id)
    for i in range(20):
        out = tr.update([[3+i*.001,0,1], [i*.001,0,1]])
        assert (out[1].id, out[0].id) == ids
    c, = tr.update([[20,0,1]])
    assert c.id not in ids
    tr.update([]); tr.update([]); tr.update([])
    fresh, = tr.update([[0,0,1]])
    assert fresh.id not in ids


def test_depth_targets_and_measurement():
    jc = np.tile([.2, .1, 2.], (6,1)); ref = ar.CausalArmRefiner(window=5)
    dz = np.full(6, np.nan); sp = np.zeros(6)
    assert np.array_equal(ref.targets(jc, dz, sp), jc)
    vals = [0., 0., 0., 0., 1.]
    result = jc.copy()
    for v in vals:
        z = np.full(6, v); result = ref.targets(jc, z, sp)
    assert result[0,0]/result[0,2] == pytest.approx(jc[0,0]/jc[0,2])
    assert result[0,1]/result[0,2] == pytest.approx(jc[0,1]/jc[0,2])
    assert result[0,2] == pytest.approx(2.) # median resists one outlier
    n=20; J=np.tile(jc, (n,1,1)); dzs=np.zeros((n,6)); s=np.zeros_like(dzs); dzs[10]=1; s[10]=.2
    ot, good = ar.offline_targets(J,dzs,s)
    assert ot.shape == J.shape and not good[10].any()
    assert np.allclose(ot[:,:,0]/ot[:,:,2], J[:,:,0]/J[:,:,2])
    dep=np.full((31,31),2000,dtype=np.uint16); dep[13,13]=0; dep[14,14]=0; dep[15,15]=500
    joints=np.tile([0.,0.,2.],(6,1)); K=(10,10,15,15)
    md,_=ar.measure_joint_depth(dep,joints,K,win=4)
    assert md[0] == pytest.approx(2.+ar.RAD[0]-2.)
    dep[11:20,11:20]=0
    md,_=ar.measure_joint_depth(dep,joints,K,win=4)
    assert np.isnan(md[0])
    joints[:,0]=100
    md,_=ar.measure_joint_depth(dep,joints,K)
    assert np.isnan(md[0])


def test_offline_targets_spike_interpolation():
    n=30; jc=np.tile(np.array([.1,.2,2.])[None,None,:],(n,6,1)); dz=np.zeros((n,6)); spread=np.zeros_like(dz)
    dz[14,:]=1; spread[14,:]=.1
    targets, good=ar.offline_targets(jc,dz,spread)
    assert not good[14].any() and targets.shape==(n,6,3)
    assert np.allclose(targets[:,:,2],2)


def _fk(pose):
    loc=Rotation.from_rotvec(np.asarray(pose).reshape(21,3)).as_matrix(); world=np.empty((22,3,3)); pos=np.zeros((22,3)); world[0]=np.eye(3)
    offsets=np.tile([.1,.05,0.],(22,1)); offsets[17]=[.12,0,0]; offsets[19]=[.26,0,0]; offsets[21]=[.25,0,0]
    offsets[16]=[-.12,0,0]; offsets[18]=[-.26,0,0]; offsets[20]=[-.25,0,0]
    for k in range(1,22):
        p=ar.PARENTS[k]; world[k]=world[p]@loc[k-1]; pos[k]=pos[p]+world[p]@offsets[k]
    return pos


def test_arm_ik_identity_and_lengths():
    rng=np.random.default_rng(9); pose=rng.normal(0,.03,63); joints=_fk(pose)
    target=np.array([joints[i] for i in (17,16,19,18,21,20)])
    out=ar.arm_ik(np.zeros(3),pose,joints,target)
    assert np.max(abs(out-pose)) < 1e-6
    shifted=target.copy(); shifted[2]+=np.array([0,.04,.02]); shifted[4]+=np.array([0,.05,.03])
    out=ar.arm_ik(np.zeros(3),pose,joints,shifted); new=_fk(out)
    for sh,el,wr in ((17,19,21),(16,18,20)):
        assert np.linalg.norm(new[el]-new[sh]) == pytest.approx(np.linalg.norm(joints[el]-joints[sh]),abs=1e-6)
        assert np.linalg.norm(new[wr]-new[el]) == pytest.approx(np.linalg.norm(joints[wr]-joints[el]),abs=1e-6)
        assert np.linalg.norm(new[sh]-joints[sh]) < .2
    d1=shifted[2]-joints[17]; d2=new[19]-new[17]
    assert np.degrees(np.arccos(np.clip(d1@d2/np.linalg.norm(d1)/np.linalg.norm(d2),-1,1))) < 2


def test_measure_from_patches_matches_direct():
    import numpy as np
    from human_smplx_estimator import arm_refine as ar
    rng = np.random.default_rng(0)
    depth = (1500 + rng.integers(-20, 20, (480, 848))).astype(np.uint16)
    depth[200:210, 300:310] = 0
    K = (600.0, 600.0, 424.0, 240.0)
    j = np.array([[(305 - 424) / 600 * 1.5, (205 - 240) / 600 * 1.5, 1.5]] + [[0.1 * k, 0.05 * k, 1.52] for k in range(1, 4)]
                 + [[10.0, 0, 1.5], [0.0, 0.0, 0.05]])      # one outside the image, one too close
    a = ar.measure_joint_depth(depth, j, K)
    b = ar.measure_from_patches(ar.joint_patches(depth, j, K), j)
    assert np.allclose(a[0], b[0], equal_nan=True) and np.allclose(a[1], b[1], equal_nan=True)


def test_merge_tracks_only_disjoint_nearby_fragments():
    import numpy as np
    from human_smplx_estimator.smplx_offline import merge_tracks
    rec = lambda x: dict(pelvis=np.array([x, 0.0, 2.0]))
    main = {i: rec(0.0) for i in range(0, 100)} | {i: rec(0.0) for i in range(200, 300)}
    frag = {i: rec(0.1) for i in range(100, 200)}                   # fills the gap near the main track: same person
    far = {i: rec(3.0) for i in range(100, 200)}                    # also disjoint but 3 m away: someone else
    concurrent = {i: rec(0.1) for i in range(0, 100)}               # co-exists with the main track: another person
    out, ids = merge_tracks({0: main, 1: frag, 2: far, 3: concurrent}, 0)
    assert ids == [1] and len(out) == 300
    out, ids = merge_tracks({0: main, 2: far, 3: concurrent}, 0)
    assert ids == [] and len(out) == 200


def test_merge_tracks_interleaved_ids_of_one_person():
    import numpy as np
    from human_smplx_estimator.smplx_offline import merge_tracks
    rec = lambda: dict(pelvis=np.array([0.0, 0.0, 2.0]))
    a = {i: rec() for i in range(0, 200) if i % 3}              # one person whose detections alternate between two ids
    b = {i: rec() for i in range(0, 200) if not i % 3}
    out, ids = merge_tracks({0: a, 1: b}, 0)
    assert ids == [1] and len(out) == 200
