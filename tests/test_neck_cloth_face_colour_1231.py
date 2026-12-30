"""(12/31, 1.39.3, the close-ups looked at before it went out: MG SUNRISE 007, a backlit profile, the face's parser not trusted) Two places
where the body parser's clothes took real skin out of the neck's mask (engine.NECK_CLOTH_OUT), neither with anything to retouch on it, so
the results were the same to a level: the lips and the chin of a head thrown back called clothes (f199: the end of the mask under the chin),
and the shaded foot of the neck between a collar's wings called clothes 0.8 to 0.9 (f68: a tenth of the mask). The clothes the parser sees
on the face are not believed (NECK_CLOTH_FACE), and where it is unsure the colour is asked too (NECK_CLOTH_COLOUR). Both only ever keep more
of the neck."""
import numpy as np
import pytest

from contour.retouch import bodyskin as BS
from contour.retouch import engine as RE

SKIN, SHIRT = (200, 150, 130), (60, 80, 160)


def _face(shape=(640, 520)):
    lm = np.zeros((68, 3), np.float32)
    for i in range(17):                                   # jaw from (160,150) round the chin (260,290) to (360,150): 200 px wide
        a = np.pi * i / 16
        lm[i, :2] = (260 - 100 * np.cos(a), 150 + 140 * np.sin(a))
    lm[17:27, :2] = [(180 + 18 * k, 120) for k in range(10)]
    lm[27:, 0] = 260
    lm[27:, 1] = np.linspace(140, 260, 41)
    lm[36:42, :2] = [(205 + 6 * k, 150) for k in range(6)]
    lm[42:48, :2] = [(285 + 6 * k, 150) for k in range(6)]
    return lm, shape


def test_clothes_on_the_face_are_the_parsers_mistake(monkeypatch):
    lm, shape = _face()
    raw = np.zeros(shape, np.float32)
    raw[420:, :] = 0.95                                   # a shirt, well under the chin (y 290)
    raw[262:300, 230:290] = 0.85                          # and the chin called clothes, to a little past the jaw: seven tenths of it on the face
    w = RE.neck_cloth_weight(raw, lm, shape)
    assert w[262:300, 230:290].max() == 0.0               # not believed
    assert w[430:, :].min() == 1.0 and w[:260].max() == 0.0
    monkeypatch.setattr(RE, "NECK_CLOTH_FACE", None)
    assert RE.neck_cloth_weight(raw, lm, shape)[280, 260] > 0.8      # (off: as 12/30 had it)


def test_a_sleeve_before_the_chin_is_believed_as_it_was():
    lm, shape = _face()
    raw = np.zeros(shape, np.float32)
    raw[270:, :300] = 0.95                                # from the chin down and off to the side: a hundredth of it on the face (c024: 0.03)
    w = RE.neck_cloth_weight(raw, lm, shape)
    assert w[270:, :300].min() == 1.0                     # all of it, the part over the chin too


def test_the_end_of_the_necks_mask_under_the_chin_stays():
    lm, shape = _face()
    raw = np.zeros(shape, np.float32)
    raw[262:304, 228:292] = 0.85                          # the lips, the chin and a strip under it (0.62 of it on the face)
    one = np.ones(shape, np.float32)
    args = (lm, None, None, shape, 1.0, 1.0, one, None, 1.5, None, None, None)
    a = RE.neck_mask(*args, cloth=None)
    b = RE.neck_mask(*args, cloth=RE.neck_cloth_weight(raw, lm, shape))
    assert a[292:304, 232:288].max() > 0.3                # the mask began there
    assert np.array_equal(a, b)                           # and does still


def _picture(shape):
    """a face and a neck of skin over a shirt: the parser's sure skin down to y 330, its sure clothes from y 420, and between them a band it
    calls clothes 0.8, the left half of it (x under 260) coloured as the skin, the right half as the shirt"""
    rgb = np.zeros(shape + (3,), np.uint8)
    rgb[:, :] = SKIN
    rgb[420:, :] = SHIRT
    rgb[330:420, 260:] = SHIRT
    raw = np.zeros(shape, np.float32)
    raw[330:420, :] = 0.8
    raw[420:, :] = 0.97
    skin = np.zeros(shape, np.float32)
    skin[100:330, 150:370] = 0.9
    return rgb, raw, skin


def test_where_the_parser_is_unsure_the_colour_is_asked():
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    before = RE.neck_cloth_weight(raw, lm, shape)
    assert np.allclose(before[330:420], 0.5) and before[430:].min() == 1.0        # (by the parser alone: half)
    w = RE.neck_cloth_weight(raw, lm, shape, skin, rgb, None)
    assert w[340:410, 100:250].max() < 0.01               # coloured as the skin: neck
    assert np.allclose(w[340:410, 270:420], 0.5)          # coloured as the shirt: the parser's say
    assert w[430:].min() == 1.0                           # the shirt itself
    assert (w <= before + 1e-7).all()


def test_what_the_parser_is_sure_of_goes_whatever_its_colour():
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    rgb[420:520, :200] = SKIN                             # a part of the sure clothes coloured as the skin (a pink sleeve: BEEP c024)
    w = RE.neck_cloth_weight(raw, lm, shape, skin, rgb, None)
    assert w[430:510, 20:180].min() == 1.0


def test_clothes_coloured_as_the_skin_and_the_colour_says_nothing():
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    rgb[:, :] = SKIN                                      # the shirt too
    w = RE.neck_cloth_weight(raw, lm, shape, skin, rgb, None)
    assert np.array_equal(w, RE.neck_cloth_weight(raw, lm, shape))


@pytest.mark.parametrize("what", ["no sure skin", "no sure clothes", "not this person's", "off", "no picture"])
def test_without_enough_to_go_by_the_parser_is_believed_as_before(what, monkeypatch):
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    own = None
    if what == "no sure skin":
        skin[:] = 0.5
    elif what == "no sure clothes":
        raw[420:] = 0.85
    elif what == "not this person's":
        own = np.zeros(shape, np.float32)                 # (the sure skin and clothes around belong to someone else)
    elif what == "off":
        monkeypatch.setattr(RE, "NECK_CLOTH_COLOUR", None)
    elif what == "no picture":
        rgb = None
    assert np.array_equal(RE.neck_cloth_weight(raw, lm, shape, skin, rgb, own), RE.neck_cloth_weight(raw, lm, shape))


def test_other_sizes_are_not_asked():
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    plain = RE.neck_cloth_weight(raw, lm, shape)
    assert np.array_equal(RE.neck_cloth_weight(raw, lm, shape, skin[::2, ::2], rgb, None), plain)
    assert np.array_equal(RE.neck_cloth_weight(raw, lm, shape, skin, rgb[::2, ::2], None), plain)
    assert np.array_equal(RE.neck_cloth_weight(raw, lm, shape, skin, rgb, np.ones((4, 4), np.float32)), plain)


def test_never_more_left_out_than_by_the_parser_alone():
    lm, shape = _face()
    rng = np.random.default_rng(7)
    import cv2
    for _k in range(4):
        raw = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), 25)
        raw = np.clip((raw - raw.min()) / (raw.max() - raw.min()) * 1.2 - 0.1, 0, 1)
        rgb = cv2.GaussianBlur((rng.random(shape + (3,)) * 255).astype(np.float32), (0, 0), 15)
        rgb = np.clip((rgb - rgb.min()) / (rgb.max() - rgb.min()) * 255, 0, 255).astype(np.uint8)
        skin = np.clip(1.0 - raw - 0.05, 0, 1)
        plain = RE.neck_cloth_weight(raw, lm, shape)
        if plain is None:
            assert RE.neck_cloth_weight(raw, lm, shape, skin, rgb, None) is None
            continue
        full = RE.neck_cloth_weight(raw, lm, shape, skin, rgb, None)
        assert full.dtype == np.float32 and (full <= plain + 1e-7).all() and full.min() >= 0.0


class _Tracker:
    pass


def test_the_necks_clothes_ask_the_colour_of_the_persons_own_picture(monkeypatch):
    lm, shape = _face()
    rgb, raw, skin = _picture(shape)
    own = np.ones(shape, np.float32)
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    monkeypatch.setattr(BS, "ownership", lambda tracker, t, p, size, others=True: (own, None))
    monkeypatch.setattr(BS, "_parse_cached", lambda tracker, p, t, rgb_u8, own_: dict(box=(0, 0, shape[1], shape[0]), cloth=u8(raw), skin=u8(skin), hair=u8(raw * 0), face=u8(skin)))
    w = RE.neck_cloth(_Tracker(), 3, 1, rgb, shape, None, lm)
    assert w[340:410, 100:250].max() < 0.01 and abs(float(w[380, 400]) - 0.5) < 0.02 and w[430:].min() > 0.99
