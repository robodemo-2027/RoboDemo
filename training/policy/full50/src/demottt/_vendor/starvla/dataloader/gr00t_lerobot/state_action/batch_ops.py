# SPDX-License-Identifier: Apache-2.0
"""
Vectorised SE(3) relative-chunking helpers.

The single-frame ``EndEffectorPose`` / ``EndEffectorActionChunk`` path in
``pose.py`` and ``action_chunking.py`` builds one scipy Rotation object per
frame and loops in pure Python, which is fine for occasional operations but
becomes the hot spot when generating relative-action statistics (millions
of poses per dataset).

The functions below produce **exactly** the same output as the single-frame
code path but in a fully batched numpy + scipy form:

  - ``rotvec_to_matrix_batch(rv)``  : (N, 3)  -> (N, 3, 3)
  - ``matrix_to_rotvec_batch(R)``   : (N, 3, 3) -> (N, 3)
  - ``xyz_rotvec_to_homogeneous(x)``: (..., 6) -> (..., 4, 4)
  - ``invert_homogeneous(T)``       : (..., 4, 4) -> (..., 4, 4)
  - ``compute_relative_xyz_rotvec_chunks(actions, refs, delta_indices)``
        : (T, 6), (M, 6), (H,) -> (M, H, 6)
        where actions[i] holds the absolute pose at step i,
              refs[j] is the reference (last state) for the j-th window,
              and delta_indices are the H offsets into actions per window.

Semantics of the last function mirror the original loop exactly:

    reference = EndEffectorPose(refs[j, :3], refs[j, 3:], rot="rotvec")
    curr      = EndEffectorPose(actions[delta_indices[k] + j, :3],
                                actions[delta_indices[k] + j, 3:], rot="rotvec")
    T_rel     = invert(ref.homogeneous) @ curr.homogeneous
    out[j, k] = concat( T_rel[:3, 3], as_rotvec(T_rel[:3, :3]) )
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def rotvec_to_matrix_batch(rv: NDArray) -> NDArray:
    """Batched axis-angle -> rotation matrix.

    Args:
        rv: (N, 3) rotation vectors.
    Returns:
        (N, 3, 3) rotation matrices, float64.
    """
    return Rotation.from_rotvec(rv).as_matrix()


def matrix_to_rotvec_batch(R: NDArray) -> NDArray:
    """Batched rotation matrix -> axis-angle. Output ``||v|| in [0, pi]``
    (matches scipy default and single-frame code).

    Args:
        R: (N, 3, 3) rotation matrices.
    Returns:
        (N, 3) rotation vectors, float64.
    """
    return Rotation.from_matrix(R).as_rotvec()


def xyz_rotvec_to_homogeneous(x: NDArray) -> NDArray:
    """(..., 6) xyz+rotvec -> (..., 4, 4) homogeneous transforms.

    Preserves any leading batch dims. Matches the single-frame
    ``EndEffectorPose(...).homogeneous`` construction.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[-1] != 6:
        raise ValueError(f"expected last dim 6 (xyz+rotvec), got shape {x.shape}")
    lead = x.shape[:-1]
    flat = x.reshape(-1, 6)
    R = rotvec_to_matrix_batch(flat[:, 3:6])                 # (N, 3, 3)
    T = np.zeros((flat.shape[0], 4, 4), dtype=np.float64)
    T[:, :3, :3] = R
    T[:, :3, 3] = flat[:, :3]
    T[:, 3, 3] = 1.0
    return T.reshape(*lead, 4, 4)


def invert_homogeneous(T: NDArray) -> NDArray:
    """Analytic inverse of rigid-body 4x4 transforms.

    Uses the closed-form ``T^{-1} = [R^T | -R^T t; 0 0 0 1]`` which is
    both exact and much faster than ``np.linalg.inv``. Matches
    ``pose.invert_transformation`` from the single-frame path.

    Args:
        T: (..., 4, 4) homogeneous transforms whose top-left 3x3 is a
           pure rotation.
    Returns:
        Same shape.
    """
    T = np.asarray(T, dtype=np.float64)
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"expected trailing shape (4, 4), got {T.shape}")
    lead = T.shape[:-2]
    flat = T.reshape(-1, 4, 4)
    R = flat[:, :3, :3]                                       # (N, 3, 3)
    t = flat[:, :3, 3:4]                                      # (N, 3, 1)
    R_T = np.transpose(R, (0, 2, 1))                          # (N, 3, 3)
    t_inv = -np.matmul(R_T, t)                                # (N, 3, 1)
    out = np.zeros_like(flat)
    out[:, :3, :3] = R_T
    out[:, :3, 3:4] = t_inv
    out[:, 3, 3] = 1.0
    return out.reshape(*lead, 4, 4)


def quat_xyzw_to_matrix_batch(q: NDArray) -> NDArray:
    """Batched quaternion (xyzw / scalar-last) -> rotation matrix.

    scipy ``Rotation.from_quat`` is xyzw-native, so no reordering is done.
    Rows whose quaternion norm is ~0 (e.g. a defensively-zeroed frame) would
    make ``from_quat`` raise; those are replaced with the identity quaternion
    ``[0, 0, 0, 1]`` so the caller degrades to "no rotation" instead of
    crashing.

    Args:
        q: (N, 4) quaternions in xyzw order.
    Returns:
        (N, 3, 3) rotation matrices, float64.
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    norms = np.linalg.norm(q, axis=1)
    bad = norms < 1e-8
    if bad.any():
        q = q.copy()
        q[bad] = np.array([0.0, 0.0, 0.0, 1.0])
    return Rotation.from_quat(q).as_matrix()


def camera_pos_to_homogeneous(cp: NDArray) -> NDArray:
    """(..., 7) camera pose (xyz + quat_xyzw) -> (..., 4, 4) homogeneous.

    Mirrors ``xyz_rotvec_to_homogeneous`` but for the camera column layout,
    whose rotation is stored as a scalar-last quaternion rather than a rotvec.
    """
    cp = np.asarray(cp, dtype=np.float64)
    if cp.shape[-1] != 7:
        raise ValueError(f"expected last dim 7 (xyz+quat_xyzw), got shape {cp.shape}")
    lead = cp.shape[:-1]
    flat = cp.reshape(-1, 7)
    R = quat_xyzw_to_matrix_batch(flat[:, 3:7])              # (N, 3, 3)
    T = np.zeros((flat.shape[0], 4, 4), dtype=np.float64)
    T[:, :3, :3] = R
    T[:, :3, 3] = flat[:, :3]
    T[:, 3, 3] = 1.0
    return T.reshape(*lead, 4, 4)


def to_world_frame_xyz_rotvec(
    actions: NDArray, camera_pos: NDArray, base_camera_pos: NDArray | None = None
) -> NDArray:
    """Map per-frame camera-frame EE poses into a common reference camera frame.

    For first-person hand data the wrist pose at frame k is expressed in that
    frame's camera frame ``C_k``. ``camera_pos[k]`` is ``T_{Ck<-C0}`` (maps a
    point from the episode's first frame C0 into Ck).

    The reference frame is chosen by ``base_camera_pos``:

      * base_camera_pos is None  -> reference is the episode first frame C0::
            H_ref[k] = inv(camera_pos[k]) @ H(actions[k])
      * base_camera_pos given (= ``camera_pos[base]`` = ``T_{Cbase<-C0}``)
        -> reference is the chunk's own base frame C_base::
            H_ref[k] = base_camera_pos @ inv(camera_pos[k]) @ H(actions[k])
                     = T_{Cbase<-C0} @ T_{C0<-Ck} @ H(actions[k])
                     = T_{Cbase<-Ck} @ H(actions[k])

    The base-frame form is what training needs: the relative-action reference
    (the state pose) lives in C_base, so the actions must be expressed in the
    SAME frame. Passing base_camera_pos = camera_pos[reference_index] makes the
    reference step's relative action exactly identity (a_rel[ref] == 0).

    Args:
        actions:         (T, 6) EE poses in xyz+rotvec, per-frame camera frames.
        camera_pos:      (T, 7) camera poses in xyz+quat_xyzw, T_{Ck<-C0}.
        base_camera_pos: optional (7,) or (1,7) reference camera pose
                         T_{Cbase<-C0}. None => reference is C0.
    Returns:
        (T, 6) EE poses in xyz+rotvec, expressed in the reference frame.
    """
    actions = np.asarray(actions, dtype=np.float64)
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError(f"actions must be (T, 6), got {actions.shape}")
    if camera_pos.ndim != 2 or camera_pos.shape[1] != 7:
        raise ValueError(f"camera_pos must be (T, 7), got {camera_pos.shape}")
    if actions.shape[0] != camera_pos.shape[0]:
        raise ValueError(
            f"actions and camera_pos must share length T: "
            f"{actions.shape[0]} vs {camera_pos.shape[0]}"
        )
    T_cam_inv = invert_homogeneous(camera_pos_to_homogeneous(camera_pos))  # (T,4,4) = T_{C0<-Ck}
    T_act = xyz_rotvec_to_homogeneous(actions)                            # (T, 4, 4)
    T_ref = np.matmul(T_cam_inv, T_act)                                   # (T,4,4) in C0
    if base_camera_pos is not None:
        base = np.asarray(base_camera_pos, dtype=np.float64).reshape(7)
        T_base = camera_pos_to_homogeneous(base.reshape(1, 7))[0]         # (4,4)=T_{Cbase<-C0}
        T_ref = np.matmul(T_base[None, :, :], T_ref)                      # -> C_base
    xyz = T_ref[:, :3, 3]                                                 # (T, 3)
    rv = matrix_to_rotvec_batch(T_ref[:, :3, :3])                         # (T, 3)
    return np.concatenate([xyz, rv], axis=-1).astype(np.float64, copy=False)


def from_world_frame_xyz_rotvec(
    actions_ref: NDArray, camera_pos: NDArray, base_camera_pos: NDArray | None = None
) -> NDArray:
    """Inverse of ``to_world_frame_xyz_rotvec``: map reference-frame poses back
    to each frame's own camera frame C_k.

    With base_camera_pos given (reference = C_base)::
        H_camk[k] = camera_pos[k] @ inv(base_camera_pos) @ H(actions_ref[k])
                  = T_{Ck<-C0} @ T_{C0<-Cbase} @ H_in_Cbase
    With base_camera_pos None (reference = C0)::
        H_camk[k] = camera_pos[k] @ H(actions_ref[k])

    Args:
        actions_ref:     (T, 6) EE poses in xyz+rotvec, in the reference frame.
        camera_pos:      (T, 7) camera poses in xyz+quat_xyzw, T_{Ck<-C0}.
        base_camera_pos: optional (7,) reference camera pose T_{Cbase<-C0}.
    Returns:
        (T, 6) EE poses in xyz+rotvec, each in its own camera frame C_k.
    """
    actions_ref = np.asarray(actions_ref, dtype=np.float64)
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    if actions_ref.ndim != 2 or actions_ref.shape[1] != 6:
        raise ValueError(f"actions_ref must be (T, 6), got {actions_ref.shape}")
    if camera_pos.ndim != 2 or camera_pos.shape[1] != 7:
        raise ValueError(f"camera_pos must be (T, 7), got {camera_pos.shape}")
    if actions_ref.shape[0] != camera_pos.shape[0]:
        raise ValueError(
            f"actions_ref and camera_pos must share length T: "
            f"{actions_ref.shape[0]} vs {camera_pos.shape[0]}"
        )
    T_in_ref = xyz_rotvec_to_homogeneous(actions_ref)                    # (T,4,4) in C_base or C0
    if base_camera_pos is not None:
        base = np.asarray(base_camera_pos, dtype=np.float64).reshape(7)
        T_base_inv = invert_homogeneous(
            camera_pos_to_homogeneous(base.reshape(1, 7))
        )[0]                                                             # (4,4)=T_{C0<-Cbase}
        T_in_ref = np.matmul(T_base_inv[None, :, :], T_in_ref)           # -> C0
    T_cam = camera_pos_to_homogeneous(camera_pos)                        # (T,4,4)=T_{Ck<-C0}
    T_cam_frame = np.matmul(T_cam, T_in_ref)                             # -> C_k
    xyz = T_cam_frame[:, :3, 3]
    rv = matrix_to_rotvec_batch(T_cam_frame[:, :3, :3])
    return np.concatenate([xyz, rv], axis=-1).astype(np.float64, copy=False)


def to_nvwa_reference_frame_xyz_rotvec(
    actions: NDArray, camera_pos: NDArray, base_camera_pos: NDArray | None = None
) -> NDArray:
    """Map NVWA per-frame camera poses into C0 or a selected camera frame.

    NVWA stores ``camera_pos[k]`` as ``T_{C0<-Ck}``, verified by projecting
    the retargeted wrists back into the source video. Therefore a pose in
    ``C_k`` is mapped to ``C_base`` as::

        H_Cbase = inv(camera_pos[base]) @ camera_pos[k] @ H_Ck

    With ``base_camera_pos=None`` the result is expressed in episode C0.
    This helper is intentionally separate from the legacy camera convention
    used by other datasets.
    """
    actions = np.asarray(actions, dtype=np.float64)
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError(f"actions must be (T, 6), got {actions.shape}")
    if camera_pos.ndim != 2 or camera_pos.shape[1] != 7:
        raise ValueError(f"camera_pos must be (T, 7), got {camera_pos.shape}")
    if actions.shape[0] != camera_pos.shape[0]:
        raise ValueError(
            "actions and camera_pos must share length T: "
            f"{actions.shape[0]} vs {camera_pos.shape[0]}"
        )
    T_common = np.matmul(
        camera_pos_to_homogeneous(camera_pos),
        xyz_rotvec_to_homogeneous(actions),
    )
    if base_camera_pos is not None:
        T_base_inv = invert_homogeneous(
            camera_pos_to_homogeneous(
                np.asarray(base_camera_pos, dtype=np.float64).reshape(1, 7)
            )
        )[0]
        T_common = np.matmul(T_base_inv[None, :, :], T_common)
    return np.concatenate(
        [T_common[:, :3, 3], matrix_to_rotvec_batch(T_common[:, :3, :3])],
        axis=-1,
    ).astype(np.float64, copy=False)


def from_nvwa_reference_frame_xyz_rotvec(
    actions_ref: NDArray, camera_pos: NDArray, base_camera_pos: NDArray | None = None
) -> NDArray:
    """Inverse of :func:`to_nvwa_reference_frame_xyz_rotvec`."""
    actions_ref = np.asarray(actions_ref, dtype=np.float64)
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    if actions_ref.ndim != 2 or actions_ref.shape[1] != 6:
        raise ValueError(f"actions_ref must be (T, 6), got {actions_ref.shape}")
    if camera_pos.ndim != 2 or camera_pos.shape[1] != 7:
        raise ValueError(f"camera_pos must be (T, 7), got {camera_pos.shape}")
    if actions_ref.shape[0] != camera_pos.shape[0]:
        raise ValueError(
            "actions_ref and camera_pos must share length T: "
            f"{actions_ref.shape[0]} vs {camera_pos.shape[0]}"
        )
    T_common = xyz_rotvec_to_homogeneous(actions_ref)
    if base_camera_pos is not None:
        T_base = camera_pos_to_homogeneous(
            np.asarray(base_camera_pos, dtype=np.float64).reshape(1, 7)
        )[0]
        T_common = np.matmul(T_base[None, :, :], T_common)
    T_camera = np.matmul(
        invert_homogeneous(camera_pos_to_homogeneous(camera_pos)),
        T_common,
    )
    return np.concatenate(
        [T_camera[:, :3, 3], matrix_to_rotvec_batch(T_camera[:, :3, :3])],
        axis=-1,
    ).astype(np.float64, copy=False)


def compute_relative_xyz_rotvec_chunks(
    actions: NDArray,
    refs: NDArray,
    delta_indices: NDArray,
) -> NDArray:
    """Vectorised drop-in for the ``for i in range(usable_length)`` +
    ``EndEffectorActionChunk(...).relative_chunking(reference_frame=...)``
    pattern used in ``RelativeActionLoader.load_relative_actions``.

    Args:
        actions: (T, 6) absolute EE poses in xyz+rotvec form across the
                 whole episode.
        refs:    (M, 6) reference poses -- one per window. Typically
                 ``state_data[state_ind : state_ind + M]``, so
                 ``refs[j] = state at chunk j``.
        delta_indices: (H,) integer offsets into ``actions`` for each
                 step within a chunk. Absolute action for chunk j, step
                 k is ``actions[delta_indices[k] + j]``.

    Returns:
        (M, H, 6) array of relative xyz+rotvec poses (float32), matching
        ``np.stack([p.xyz_rotvec for p in traj.poses], dtype=np.float32)``
        of the single-frame path.
    """
    actions = np.asarray(actions, dtype=np.float64)
    refs = np.asarray(refs, dtype=np.float64)
    delta_indices = np.asarray(delta_indices, dtype=np.int64)

    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError(f"actions must be (T, 6), got {actions.shape}")
    if refs.ndim != 2 or refs.shape[1] != 6:
        raise ValueError(f"refs must be (M, 6), got {refs.shape}")
    if delta_indices.ndim != 1:
        raise ValueError(f"delta_indices must be 1-D, got shape {delta_indices.shape}")

    M = refs.shape[0]
    H = delta_indices.shape[0]

    # 1. Build (M, 4, 4) inverse references.
    T_ref = xyz_rotvec_to_homogeneous(refs)                  # (M, 4, 4)
    T_ref_inv = invert_homogeneous(T_ref)                    # (M, 4, 4)

    # 2. Build (M, H) index grid into `actions` and gather absolute chunk
    #    poses in one shot.
    #    chunk_idx[j, k] = delta_indices[k] + j
    j = np.arange(M, dtype=np.int64)[:, None]                # (M, 1)
    k = delta_indices[None, :]                               # (1, H)
    chunk_idx = k + j                                        # (M, H)
    if chunk_idx.max() >= actions.shape[0]:
        raise IndexError(
            f"chunk_idx.max()={chunk_idx.max()} exceeds actions.shape[0]={actions.shape[0]}. "
            f"Caller must ensure M <= T - delta_indices.max()."
        )
    abs_actions = actions[chunk_idx]                         # (M, H, 6)
    T_abs = xyz_rotvec_to_homogeneous(abs_actions)           # (M, H, 4, 4)

    # 3. Batched T_ref_inv @ T_abs   -->  (M, H, 4, 4)
    T_rel = np.matmul(T_ref_inv[:, None, :, :], T_abs)       # (M, H, 4, 4)

    # 4. Extract translation + rotvec in one batched call.
    R_rel = T_rel[..., :3, :3].reshape(-1, 3, 3)             # (M*H, 3, 3)
    rv_rel = matrix_to_rotvec_batch(R_rel).reshape(M, H, 3)  # (M, H, 3)
    xyz_rel = T_rel[..., :3, 3]                              # (M, H, 3)

    out = np.concatenate([xyz_rel, rv_rel], axis=-1).astype(np.float32, copy=False)
    return out
