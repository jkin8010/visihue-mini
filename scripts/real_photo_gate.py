#!/usr/bin/env python3
"""ACCEPTANCE G6: score a checkpoint on real photos outside the training domain.

The mask metrics that used to gate releases (fgIoU, alpha MAE) average over hundreds of thousands of
pixels, so a checkpoint that erased every cat whisker still passed them. This gate measures what those
numbers cannot see: thin structures, openwork, interior opacity, and how much of the matte left soft.

Reference structures come from a second matte (BiRefNet-V2 by default). "Thin" is what a 3x3 opening
removes from that reference. A hole is a background component enclosed by foreground; retention matches
holes by location, not by count, so opening the same number of spurious holes elsewhere does not score.

    scripts/real_photo_gate.py --onnx model.onnx --images photos/ --reference birefnet/matte/
      --min-core 0.95 --max-soft 0.05 --min-thin 0.5 --min-holes 0.5

Exit codes: 0 pass, 1 a threshold missed or the inputs misconfigured (unusable --images, no reference
matte for any photo, coverage below --min-coverage), 2 only for a missing dependency (cv2, onnxruntime).
Misconfiguration fails closed: a skip must never be reachable by pointing the gate at the wrong place.
"""

import argparse
import os
import sys

import numpy as np
from PIL import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from onnx_input import normalize  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def index(dirpath):
    """stem -> path for every readable image, resolved once and deterministically.

    Scanning per photo made this O(photos x files); a stable sort also fixes which duplicate-extension
    stem wins, so a release verdict cannot change with filesystem order.
    """
    out = {}
    for name in sorted(os.listdir(dirpath)):
        base, ext = os.path.splitext(name)
        if ext.lower() in EXTS and base not in out:
            out[base] = os.path.join(dirpath, name)
    return out


def load_gray(path, size):
    return np.asarray(Image.open(path).convert("L").resize(size, Image.BILINEAR), np.float32) / 255.0


def thin_of(mask, cv2):
    m = mask.astype(np.uint8)
    opened = cv2.dilate(cv2.erode(m, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8))
    return mask & ~opened.astype(bool)


def erode(mask, cv2, k=5):
    return cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)


def hole_components(mask, cv2, min_area=20):
    """Background components fully enclosed by foreground, with their statistics."""
    inv = (~mask).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, 8)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    keep = [i for i in range(1, n) if i not in border and stats[i, cv2.CC_STAT_AREA] > min_area]
    return lab, keep, stats


def main():
    ap = argparse.ArgumentParser(description="Real-photo acceptance gate (G6)")
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True, help="directory of RGB photos")
    ap.add_argument("--reference", required=True, help="directory of reference mattes")
    ap.add_argument("--min-core", type=float, default=0.95)
    ap.add_argument("--max-soft", type=float, default=0.05)
    ap.add_argument("--min-thin", type=float, default=0.5)
    ap.add_argument("--min-holes", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--min-coverage",
        type=float,
        default=0.5,
        help="smallest fraction of photos that must have a reference matte",
    )
    args = ap.parse_args()

    if ort is None:
        print("G6 SKIP: onnxruntime is not installed")
        return 2
    try:
        import cv2
    except ImportError:
        print("G6 SKIP: opencv-python is required")
        return 2

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    side = sess.get_inputs()[0].shape[2]
    if not isinstance(side, int) or side <= 0:
        print("G6 FAIL: the graph has a dynamic input size; export with --size first (got %r)" % (side,))
        return 1

    rows = []
    core = []
    core_skipped = 0
    soft = []
    thin_hits = thin_total = 0.0
    hole_ref = hole_kept = 0
    if args.limit < 0:
        # available[:-2] would silently score the wrong sample. ap.error() would exit 2, which this
        # script reserves for "nothing could be measured"; a misconfiguration is a failure.
        print("G6 FAIL: --limit must be 0 (all) or a positive count")
        return 1
    try:
        photo_index = index(args.images)
        ref_index = index(args.reference)
    except OSError as err:
        # NotADirectoryError and PermissionError are OSError siblings: --images pointing at a file, or
        # an unreadable mount, should print the gate's own diagnostic, not a traceback.
        print("G6 FAIL: cannot read directory: %s" % err)
        return 1
    available = sorted(photo_index)
    if args.limit:
        available = available[: args.limit]
    missing = 0
    for stem in available:
        photo = photo_index[stem]
        ref = ref_index.get(stem)
        if ref is None:
            missing += 1
            continue
        size = Image.open(photo).size
        im = Image.open(photo).convert("RGB").resize((side, side), Image.BILINEAR)
        x = normalize(np.asarray(im, np.float32) / 255.0).transpose(2, 0, 1)[None]
        alpha = None
        for val in sess.run(None, {name: np.ascontiguousarray(x)}):
            v = np.asarray(val, np.float32)
            if len(v.shape) == 4 and v.shape[1] == 1:
                alpha = 1.0 / (1.0 + np.exp(-v[0, 0]))
        if alpha is None:
            print("G6 FAIL: the graph exposes no single-channel alpha output")
            return 1
        # Soft share belongs on the model's own grid. Resizing a 512-wide matte up to a 4000 px photo
        # turns every hard edge into a ramp a few hundred pixels wide, and that interpolation halo alone
        # can exceed --max-soft for a matte that is crisp at model resolution. The thin, hole and core
        # comparisons do need the full-resolution frame because they are measured against the reference.
        soft_a = float(((alpha > 0.05) & (alpha < 0.95)).mean())
        alpha = np.asarray(
            Image.fromarray((alpha * 255).astype(np.uint8)).resize(size, Image.BILINEAR), np.float32
        ) / 255.0
        rmask = load_gray(ref, size) > 0.5
        omask = alpha > 0.5

        th = thin_of(rmask, cv2)
        # No thin reference pixels means nothing to measure on this photo, not a failure.
        rec = float((alpha[th] > 0.5).mean()) if th.any() else 1.0

        # The core is the eroded reference foreground; if the reference is thinner than the kernel the
        # selection is empty and averaging over it yields NaN, which would pass any comparison silently.
        core_m = erode(rmask, cv2)
        # A reference narrower than the core kernel has no interior to measure. Scoring it 0.0 would
        # fail the gate for want of a subject, the opposite polarity to the thin fallback above, so it is
        # left out of the average and counted instead.

        rlab, rids, rstats = hole_components(rmask, cv2)
        olab, oids, ostats = hole_components(omask, cv2)
        # One-to-one and size-bounded. Membership in "any predicted hole" lets a model that erases
        # every rib score a perfect 1.0 by merging the whole lattice into one background blob, which
        # is the failure this gate exists to catch. Matching inside each component bounding box also
        # keeps the cost at the hole area instead of the whole map.
        oidset = set(int(v) for v in oids)
        used = set()
        kept = 0
        for i in rids:
            x0, y0, w, h, area = rstats[i]
            ys, xs = np.where(rlab[y0:y0 + h, x0:x0 + w] == i)
            if not len(ys):
                continue
            vals = olab[y0 + ys, x0 + xs]
            best, best_n = -1, 0
            for v in np.unique(vals):
                v = int(v)
                # Reject inadmissible candidates before scoring them: taking the largest overlap first
                # and checking the size bound afterwards discarded a valid match because an oversized
                # merged blob happened to overlap more.
                if v <= 0 or v in used or v not in oidset:
                    continue
                if ostats[v, cv2.CC_STAT_AREA] > 4 * area:
                    continue
                n = int((vals == v).sum())
                if n > best_n:
                    best, best_n = v, n
            if best < 0 or best_n / max(area, 1) <= 0.5:
                continue
            used.add(best)
            kept += 1
        core_a = float(alpha[core_m].mean()) if core_m.any() else float("nan")
        if core_m.any():
            core.append(core_a)
        else:
            core_skipped += 1
        rows.append((stem, rec, len(rids), kept, core_a, soft_a))
        thin_hits += rec * float(th.sum())
        thin_total += float(th.sum())
        hole_ref += len(rids)
        hole_kept += kept
        soft.append(soft_a)

    if not rows:
        # Photos exist but none matched: that is a misconfigured gate, not an unmeasurable model, and
        # returning 2 here would let acceptance.sh record a skip and release anyway.
        if available:
            print(
                "G6 FAIL: coverage 0.00 < %.2f: none of %d photos has a matte in %s"
                % (args.min_coverage, len(available), args.reference)
            )
            return 1
        # A configured --images with nothing usable in it is a misconfiguration of the same class as
        # zero coverage, not an unmeasurable model.
        print("G6 FAIL: no photos found in %s" % args.images)
        return 1

    print("%-26s %-7s %-9s %-7s %-8s" % ("photo", "thin", "holes", "core", "soft"))
    for stem, rec, hr, hk, ca, sa in rows:
        print("%-26s %-7.3f %-9s %-7.3f %-8.4f" % (stem[:26], rec, "%d/%d" % (hk, hr), ca, sa))
    # Aggregates mirror the per-photo "nothing to measure" fallback; a set of solid subjects must not
    # fail the gate for want of thin structure.
    thin_recall = thin_hits / thin_total if thin_total > 0 else 1.0
    hole_share = hole_kept / hole_ref if hole_ref else 1.0
    mean_core = float(np.mean(core)) if core else float("nan")
    mean_soft = float(np.mean(soft))
    print(
        "G6 over %d/%d photos (no reference for %d, no measurable core for %d): thin %.4f>=%.2f | holes %d/%d=%.4f>=%.2f | core %.4f>=%.2f | soft %.4f<=%.2f"
        % (
            len(rows),
            len(available),
            missing,
            core_skipped,
            thin_recall,
            args.min_thin,
            hole_kept,
            hole_ref,
            hole_share,
            args.min_holes,
            mean_core,
            args.min_core,
            mean_soft,
            args.max_soft,
        )
    )
    fails = []
    coverage = len(rows) / max(len(available), 1)
    if coverage < args.min_coverage:
        fails.append(
            "coverage %.2f < %.2f: %d of %d photos had a reference matte"
            % (coverage, args.min_coverage, len(rows), len(available))
        )
    if thin_recall < args.min_thin:
        fails.append("thin recall %.4f < %.2f" % (thin_recall, args.min_thin))
    if hole_share < args.min_holes:
        fails.append("hole retention %.4f < %.2f" % (hole_share, args.min_holes))
    if not core:
        # Fail closed: an unmeasurable core is not a passed core check.
        fails.append("no photo has a measurable interior; core opacity unverified")
    elif mean_core < args.min_core:
        fails.append("core alpha %.4f < %.2f" % (mean_core, args.min_core))
    if mean_soft > args.max_soft:
        fails.append("soft share %.4f > %.2f" % (mean_soft, args.max_soft))
    for f in fails:
        print("G6 FAIL:", f)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
