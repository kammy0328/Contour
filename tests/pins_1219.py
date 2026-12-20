"""(12/19) The defaults the picture-holding tests are pinned back from: the user's local copy's 33 values taken as defaults on 12/12 (m3, 74a92b1),
and the retouch changes of 12/13..12/19 that change a picture on purpose (each checked on its own test and the regression set). A test that holds an
older picture calls pin_old_defaults(monkeypatch) and keeps holding what it held."""
M3_OLD = {
    ("detect", "BUMP_MAX"): (0.16, 0.26), ("detect", "NET_KEEP_RULE_BUMP"): False,
    ("engine", "SKIN_FS_G"): (1.35, 0.7, 0.3, 0.2, 0.2, 0.45), ("engine", "STEADY_BOX_CHECK"): 6, ("engine", "SKIN_EDGE_KEEP"): 0.04,
    ("engine", "HOLD_OFF"): (0.07, 0.11), ("engine", "EYE_ZONE"): (1.2, 0.80, 0.45), ("engine", "EYE_DEPTH"): (0.05, 0.12),
    ("engine", "FINAL_NOSE_WING"): 0.38, ("engine", "FINAL_NOSE_PAD"): 0.025, ("engine", "FINAL_NOSE_SIG"): 0.008, ("engine", "FINAL_NOSE_HF"): 0.006,
    ("engine", "FINAL_BUMP_LIGHT"): (0.06, 0.08), ("engine", "FINAL_BUMP_TOP"): 0.025, ("engine", "FINAL_BUMP_ALONE"): 0.05,
    ("engine", "FINAL_BUMP_BUSY"): 0.12, ("engine", "APPLY_SCALE_WF"): None,
    ("skin", "FEAT_SOFT"): 0.022, ("skin", "PF_FEAT"): 0.02, ("skin", "PF_FEAT_SOFT"): 0.012, ("skin", "PF_MOUTH"): 0.035, ("skin", "PF_MOUTH_SOFT"): 0.015,
    ("skin", "MATTE_HOLES"): 0.5, ("skin", "SIDE_REACH"): (0.45, 0.85), ("skin", "PARSE_REACH"): 0.25,
    ("skin", "FS_G"): (1.35, 0.70, 0.36, 0.33, 0.45, 0.80), ("skin", "FS_SHAPE"): (1.0, 1.0, 1.0, 0.7, 0.42, 0.6), ("skin", "FS_EDGE_GRAD"): (0.03, 0.08),
    ("skin", "FS_GRAIN"): 2.0, ("temporal", "STEADY_FB"): 1.0, ("temporal", "STEADY_MIN"): (3.0, 7.0),
}
NEW_OFF = {
    ("engine", "TEXTURE_EDGE_FREE"): 0, ("engine", "TEXTURE_REACH"): None, ("engine", "TEXTURE_ALONE"): 0, ("engine", "TEXTURE_SMOOTH_IN"): False,
    ("engine", "TEXTURE_LINE_HOLD"): 0, ("engine", "TEXTURE_FEAT_GROW"): 0, ("engine", "BUMP_FLOOR"): None, ("engine", "HOLD_MOLE_SHADE"): 0,
    ("engine", "LID_SPOTS"): None,
    ("skin", "FEAT_LIPS_ONLY"): False, ("skin", "BROW_WIDE"): None, ("temporal", "STEADY_WIN"): 3,
}


def pin_old_defaults(monkeypatch, sets=(M3_OLD, NEW_OFF)):
    import importlib
    for s in sets:
        for (mod, name), val in s.items():
            m = importlib.import_module("contour.retouch." + mod)
            if hasattr(m, name):
                monkeypatch.setattr(m, name, val)


MAIN = {
    ('detect', 'BUMP_MAX'): (0.16, 0.26),
    ('detect', 'NET_KEEP_RULE_BUMP'): False,
    ('engine', 'APPLY_SCALE_WF'): None,
    ('engine', 'EYE_DEPTH'): (0.05, 0.12),
    ('engine', 'EYE_ZONE'): (1.2, 0.8, 0.45),
    ('engine', 'FINAL_BUMP_ALONE'): 0.05,
    ('engine', 'FINAL_BUMP_BUSY'): 0.12,
    ('engine', 'FINAL_BUMP_LIGHT'): (0.06, 0.08),
    ('engine', 'FINAL_BUMP_TOP'): 0.025,
    ('engine', 'FINAL_NOSE_HF'): 0.006,
    ('engine', 'FINAL_NOSE_PAD'): 0.025,
    ('engine', 'FINAL_NOSE_SIG'): 0.008,
    ('engine', 'FINAL_NOSE_WING'): 0.38,
    ('engine', 'HAIR_GATE_EDGES'): None,
    ('engine', 'HAIR_GATE_STRANDS'): None,
    ('engine', 'HOLD_OFF'): (0.07, 0.11),
    ('engine', 'NECK_STRAND'): (0.15, 35.0, 5.0, 0.03),
    ('engine', 'NECK_STRAND_DARK'): (0.45, 0.05),
    ('engine', 'SKIN_EDGE_KEEP'): 0.04,
    ('engine', 'SKIN_FS_G'): (1.35, 0.7, 0.3, 0.2, 0.2, 0.45),
    ('engine', 'STEADY_BOX_CHECK'): 6,
    ('skin', 'FEAT_SOFT'): 0.022,
    ('skin', 'FS_G'): (1.35, 0.7, 0.36, 0.33, 0.45, 0.8),
    ('skin', 'FS_GRAIN'): 2.0,
    ('skin', 'FS_SHAPE'): (1.0, 1.0, 1.0, 0.7, 0.42, 0.6),
    ('skin', 'MATTE_HOLES'): 0.5,
    ('skin', 'PARSE_REACH'): 0.25,
    ('skin', 'PF_FEAT'): 0.02,
    ('skin', 'PF_FEAT_SOFT'): 0.012,
    ('skin', 'PF_MOUTH'): 0.035,
    ('skin', 'PF_MOUTH_SOFT'): 0.015,
    ('skin', 'SIDE_REACH'): (0.45, 0.85),
    ('temporal', 'STEADY_FB'): 1.0,
    ('temporal', 'STEADY_MIN'): (3.0, 7.0),
}
NEW_OFF2 = {
    ('autospots', 'AUTO_SPOTS'): False,          # (12/20 on by default: the 1.22.2 render had no spots looked for through the shot)
    ('engine', 'BUMP_FLOOR'): None,
    ('engine', 'LID_SPOTS'): None,
    ('engine', 'CREASE_HAIR'): None,
    ('engine', 'HAIR_GATE_JOINED'): None,
    ('engine', 'HOLD_MOLE_SHADE'): 0,
    ('engine', 'NECK_ALONG'): None,
    ('engine', 'NECK_STRAND_FULL'): False,
    ('engine', 'NOSE_RIM'): None,
    ('engine', 'STEADY_FILLED'): False,
    ('engine', 'STEADY_PICTURE'): None,
    ('engine', 'TEXTURE_ALONE'): 0,
    ('engine', 'TEXTURE_EDGE_FREE'): 0,
    ('engine', 'TEXTURE_FEAT_GROW'): 0,
    ('engine', 'TEXTURE_LINE_HOLD'): 0,
    ('engine', 'TEXTURE_NOSE_HL'): 0,
    ('engine', 'TEXTURE_REACH'): None,
    ('engine', 'TEXTURE_SMOOTH_IN'): False,
    ('engine', 'HAIR_GATE_EDGES_LINKED'): None,
    ('engine', 'FACE_SIZE_STEADY'): 0,
    ('engine', 'FOCUS_ZONE_DOUBT'): None,
    ('skin', 'BROW_WIDE'): None,
    ('skin', 'FEAT_LIPS_ONLY'): False,
    ('skin', 'FS_EDGE_NOSE'): 0,
    ('temporal', 'STEADY_WIN'): 3,
}
