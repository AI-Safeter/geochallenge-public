"""Neural matcher worker: JSON lines over stdin/stdout, models loaded once.

Protocol (one JSON object per line):
  {"op": "load", "query": PATH}         -> {"ok": true, "device": "cuda:2"}
  {"op": "match", "images": [PATH...]}  -> {"results": [{image, inliers, matches}], "seconds": s}
  {"op": "vpr", "query": PATH, "images": [PATH...]}
                                       -> {"similarities": [float|null], "device": ...}
  {"op": "roma", "images": [PATH...]}   -> {"results": [{image, points, confidence}], ...}
  {"op": "romav2", "images": [PATH...]} -> {"results": [{image, size, points, confidence}], ...}
  {"op": "segment", "images": [PATH...]}
                                       -> {"results": [{image, width, height, grid, classes}],
                                           "class_names": [...], "device": ...}
  {"op": "close"}                      -> {"ok": true}

LoFTR inliers are MAGSAC fundamental-matrix inliers among matches whose
confidence is at least 0.5. MegaLoc returns 8448-d L2-normalised descriptors.
RoMa (and RoMa v2 through vismatch) returns sampled dense correspondences
(x0, y0, x1, y1) plus confidences so the caller can score them with the
package's own MAGSAC scorer. ``segment`` returns a downsampled SegFormer
(ADE20k) class grid as a flat row-major list.
"""
import json
import os
import sys
import time

# The worker runs as a plain script inside its own venv, so the repo root is
# put on the path to reach the single GEOCHAL_THREADS helper in util.py.
REPO_ROOT = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from geochallenge.util import CACHE_ROOT, thread_count  # noqa: E402
from geochallenge.gpu import close_notice, pick_device  # noqa: E402  (takes the notice fd)

PROTOCOL = None
# Op being answered (for the memory log) and its logger, set by main().
CURRENT_OP = None
PEAK_LOGGER = None


def setup_protocol():
    """Reserve stdout for JSON replies; every other print goes to stderr."""
    global PROTOCOL
    if PROTOCOL is None:
        PROTOCOL = sys.stdout
        sys.stdout = sys.stderr
    return PROTOCOL


CONFIDENCE = 0.5
MAX_SIDE = 840
# Use a GPU only with this much free memory (8 GB protects shared servers; the 8 GB RTX 4060
# on the PC needs GEOCHAL_GPU_MIN_FREE_GB=6).
GPU_MIN_FREE = float(os.environ.get("GEOCHAL_GPU_MIN_FREE_GB", "8")) * 1024 ** 3
GPU_BATCH = 4
CPU_BATCH = 1
VPR_SIZE = 322
VPR_MEAN = (0.485, 0.456, 0.406)
VPR_STD = (0.229, 0.224, 0.225)
VPR_BATCH = 128
ROMA_SAMPLES = 4000
ROMA_CONFIDENCE = 0.5
SEGMENTER = "nvidia/segformer-b0-finetuned-ade-512-512"
SEGMENT_GRID = (96, 72)
# RoMa checkpoints, already inside <TORCH_HOME>/hub/checkpoints (no downloads).
ROMA_CHECKPOINT = "roma_outdoor.pth"
DINOV2_CHECKPOINT = "dinov2_vitl14_pretrain.pth"
# ADE20k labels that move with season, wind or light: masked for certainty_fraction_fixed.
SOFT_CLASSES = {"tree", "grass", "plant", "field", "flower", "palm", "earth", "sand",
                "water", "sea", "river", "lake", "land", "dirt track", "snow"}


def load_checkpoint(filename, url, torch):
    """Read a RoMa checkpoint on the CPU, from the local torch cache.

    romatch loads both checkpoints with ``map_location=device``, which parks
    ~1.7 GiB of checkpoint state on the GPU while ``.to(device)`` builds the
    model copy next to it; loading on the CPU keeps both out of VRAM. The
    file already sits in the repo cache, so nothing is downloaded - the URL
    is only a last resort when the local copy is missing.
    """
    for root in (os.environ.get("TORCH_HOME"), CACHE_ROOT):
        if root:
            path = os.path.join(root, "hub", "checkpoints", filename)
            if os.path.exists(path):
                return torch.load(path, map_location="cpu", weights_only=False)
    path = os.path.join(torch.hub.get_dir(), "checkpoints", filename)
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=False)
    return torch.hub.load_state_dict_from_url(url, map_location="cpu")


def free_vpr_before_roma(request):
    """True when MegaLoc may be dropped ahead of the RoMa phase.

    Every sender in the package runs its vpr ops before the first roma op of
    one session (tilesolve: rank_by_vpr -> roma_frac50; vmatch: vpr -> dense),
    so the default flag says "no more vpr ops follow". A caller that
    interleaves them passes ``{"free_vpr": false}`` or sets
    GEOCHAL_FREE_VPR_ON_ROMA=0; a later vpr op then reloads MegaLoc lazily
    (``get_vpr``) and the embedding cache still answers for seen images.
    """
    flag = request.get("free_vpr")
    if flag is None:
        flag = os.environ.get("GEOCHAL_FREE_VPR_ON_ROMA", "1")
    return str(flag).strip().lower() not in ("0", "false", "off", "no", "")


def log_peak(tag):
    """Item 4: allocator peak on stderr after every op; never fatal."""
    if PEAK_LOGGER is None:
        return
    try:
        PEAK_LOGGER(tag)
    except Exception:
        pass


def write_mem_line(line):
    """Write a memory log line to stderr without ever blocking the worker.

    deepmatch.Worker keeps stderr in a pipe it only reads after the worker
    exits, so per-op lines would fill the 64 KiB buffer during a long
    session (calibrate runs ~1500 ops) and freeze the next write. The pipe
    is grown to 1 MiB once, and a line is skipped when it is nearly full -
    bytes past the pipe buffer cannot be read by anyone anyway.
    """
    try:
        import fcntl
        import termios
        if not getattr(write_mem_line, "sized", False):
            try:
                fcntl.fcntl(2, fcntl.F_SETPIPE_SZ, 1 << 20)
            except OSError:
                pass
            write_mem_line.sized = True
        buf = bytearray(4)
        fcntl.ioctl(2, termios.FIONREAD, buf, True)  # bytes waiting for a reader
        pending = int.from_bytes(buf, sys.byteorder)
        if fcntl.fcntl(2, fcntl.F_GETPIPE_SZ) - pending < len(line) + 1024:
            return
    except Exception:
        pass
    print(line, end="", file=sys.stderr, flush=True)


def peak_report(tag, torch, device):
    """Print the CUDA allocator peak to stderr (one line per op)."""
    # Off by default: the parent does not drain stderr, so an always-on log could fill the pipe.
    if os.environ.get("GEOCHAL_MEM_LOG") != "1":
        return
    if device == "cpu" or not torch.cuda.is_initialized():
        return
    write_mem_line(f"[mem] op={tag} "
                   f"max_memory_reserved={torch.cuda.max_memory_reserved(device) / 2 ** 20:.1f}MiB "
                   f"max_memory_allocated={torch.cuda.max_memory_allocated(device) / 2 ** 20:.1f}MiB\n")
    torch.cuda.reset_peak_memory_stats(device)  # per-op peaks, not a running maximum


def free_gpu(torch, wait=None):
    """``(index, lock)``: a CUDA GPU this worker may fill, else ``(None, None)``.

    The matcher is a heavy user: it takes the GPU's lock exclusively (geochallenge.gpu)
    BEFORE its first CUDA call, then needs more than GEOCHAL_GPU_MIN_FREE_GB free on it.
    The lock is kept for the worker's life (its models stay in VRAM until it exits). A
    GPU still locked by another run after GEOCHAL_GPU_LOCK_WAIT seconds means the CPU.
    """
    try:
        if not torch.cuda.is_available():  # no CUDA context is created by these two
            return None, None
        count = torch.cuda.device_count()
    except Exception:  # driver mismatch / probe failure: stay on CPU
        return None, None

    def fits(index):
        free, _total = torch.cuda.mem_get_info(index)
        return free > GPU_MIN_FREE

    return pick_device(range(count), fits, shared=False, wait=wait, label="matcher")


def load_gray(path, cv2, max_side=MAX_SIDE):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    scale = max_side / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_AREA)
    return image


def load_rgb(path, cv2):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor(image, torch, np, device):
    """(1, 1, H, W) float tensor; both sides padded to a multiple of 8."""
    height, width = image.shape
    pad_h, pad_w = (-height) % 8, (-width) % 8
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w)), mode="edge")
    return torch.from_numpy(image)[None, None].float().to(device) / 255.0


def vpr_tensor(image, torch, cv2, device):
    """322x322 ImageNet-normalised RGB tensor for MegaLoc."""
    resized = cv2.resize(image, (VPR_SIZE, VPR_SIZE), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float().permute(2, 0, 1).to(device) / 255.0
    mean = torch.tensor(VPR_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(VPR_STD, device=device).view(3, 1, 1)
    return (tensor - mean) / std


def ransac_inliers(points0, points1, cv2, np):
    if len(points0) < 8:
        return 0
    cv2.setRNGSeed(0)
    try:
        _, mask = cv2.findFundamentalMat(points0.astype(np.float32),
                                        points1.astype(np.float32),
                                        cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
    except cv2.error:  # OpenCV 5 USAC asserts on degenerate point sets
        return 0
    return int(mask.sum()) if mask is not None else 0


def respond(payload):
    setup_protocol()
    PROTOCOL.write(json.dumps(payload) + "\n")
    PROTOCOL.flush()
    log_peak(CURRENT_OP or "invalid")


def main():
    global CURRENT_OP, PEAK_LOGGER
    setup_protocol()
    import cv2
    import numpy as np
    import torch

    torch.set_num_threads(thread_count())
    torch.manual_seed(0)
    np.random.seed(0)
    cv2.setRNGSeed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = "cpu"
    # Kept referenced until exit, also after a CUDA failure moves the matching to the
    # CPU: other models may still sit on the GPU. Process exit releases it.
    index, gpu_lock = free_gpu(torch)  # noqa: F841 (held, never read)
    close_notice()  # the GPU lines are written; the parent's stderr is not ours to keep
    if index is not None:
        device = f"cuda:{index}"
    amp = device != "cpu"
    batch_size = GPU_BATCH if device != "cpu" else CPU_BATCH
    state = {}
    vpr_memory = {}

    def report_peak(tag):
        # Item 4: one stderr line per op; reads `device` live, so the CPU
        # fallback after a CUDA OOM is honoured.
        peak_report(tag, torch, device)

    PEAK_LOGGER = report_peak

    def get_loftr():
        if "loftr" not in state:
            from kornia.feature import LoFTR
            model = LoFTR(pretrained="outdoor").eval()
            if device != "cpu":
                model = model.to(device)
            state["loftr"] = model
        return state["loftr"]

    def get_vpr():
        if "vpr" not in state:
            model = torch.hub.load("gmberton/MegaLoc", "get_trained_model",
                                   trust_repo=True).eval()
            if device != "cpu":
                model = model.to(device)
            state["vpr"] = model
        return state["vpr"]

    def get_roma():
        if "roma" not in state:
            from romatch import roma_outdoor
            from romatch.models.model_zoo import weight_urls
            # Item 1: both checkpoints are read on the CPU first. romatch's
            # own default is map_location=device, which puts ~1.7 GiB of
            # checkpoint state on the GPU while .to(device) + load_state_dict
            # build the model copy beside it.
            weights = load_checkpoint(ROMA_CHECKPOINT,
                                      weight_urls["romatch"]["outdoor"], torch)
            dinov2_weights = load_checkpoint(DINOV2_CHECKPOINT,
                                             weight_urls["dinov2"], torch)
            state["roma"] = roma_outdoor(device=device, weights=weights,
                                         dinov2_weights=dinov2_weights,
                                         use_custom_corr=False)
            del weights, dinov2_weights
            if device != "cpu":
                # The model is on the GPU now: return the free blocks (any
                # earlier phase's leftovers) to the driver before matching.
                torch.cuda.empty_cache()
        return state["roma"]

    def get_segmenter():
        if "segformer" not in state:
            from transformers import SegformerForSemanticSegmentation
            model = SegformerForSemanticSegmentation.from_pretrained(SEGMENTER).eval()
            if device != "cpu":
                model = model.to(device)
            state["segformer"] = model
        return state["segformer"]

    def segment_path(path):
        from transformers import SegformerImageProcessor
        model = get_segmenter()
        processor = state.get("seg_processor")
        if processor is None:
            processor = SegformerImageProcessor.from_pretrained(SEGMENTER)
            state["seg_processor"] = processor
        image = load_rgb(path, cv2)
        if image is None:
            return None
        height, width = image.shape[:2]
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        grid_w, grid_h = SEGMENT_GRID
        small = torch.nn.functional.interpolate(
            logits, size=(grid_h, grid_w), mode="bilinear", align_corners=False)
        return {"image": path, "width": width, "height": height,
                "grid": [grid_w, grid_h],
                "classes": small.argmax(1)[0].reshape(-1).cpu().tolist()}

    query_tensor = None
    query_path = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            CURRENT_OP = "invalid"
            respond({"error": "invalid JSON request"})
            continue
        op = request.get("op")
        CURRENT_OP = op or "invalid"
        if op == "load":
            query_path = request.get("query")
            image = load_gray(query_path, cv2)
            if image is None:
                respond({"error": f"cannot read query image: {query_path}"})
                continue
            query_tensor = to_tensor(image, torch, np, device)
            # The sky/road mask belongs to the query: a new query must not reuse the old one
            # (calibrate.py scores 80 queries in one session).
            state.pop("query_segment", None)
            respond({"ok": True, "device": device})
        elif op == "match":
            if query_tensor is None:
                respond({"error": "no query loaded"})
                continue
            matcher = get_loftr()
            started = time.time()
            results = []
            groups = {}
            for path in request.get("images") or []:
                image = load_gray(path, cv2)
                if image is None:
                    results.append({"image": path, "inliers": 0, "matches": 0})
                else:
                    groups.setdefault(image.shape, []).append((path, image))
            for items in groups.values():
                for start in range(0, len(items), batch_size):
                    chunk = items[start:start + batch_size]
                    batch = torch.cat([to_tensor(image, torch, np, device)
                                       for _path, image in chunk], dim=0)
                    query_batch = query_tensor.repeat(len(chunk), 1, 1, 1)
                    try:
                        with torch.no_grad(), torch.autocast(
                                device_type="cuda", dtype=torch.float16, enabled=amp):
                            out = matcher({"image0": query_batch, "image1": batch})
                    except RuntimeError:
                        if device == "cpu":
                            raise
                        # CUDA failed mid-run: retry this chunk on CPU, fp32
                        device = "cpu"
                        amp = False
                        matcher = matcher.to("cpu")
                        query_tensor = query_tensor.to("cpu")
                        with torch.no_grad():
                            out = matcher({"image0": query_tensor.repeat(len(chunk), 1, 1, 1),
                                           "image1": batch.to("cpu")})
                    batch_index = out["batch_indexes"].cpu().numpy()
                    points0 = out["keypoints0"].cpu().numpy()
                    points1 = out["keypoints1"].cpu().numpy()
                    confidence = out["confidence"].cpu().numpy()
                    for b, (path, _image) in enumerate(chunk):
                        keep = (batch_index == b) & (confidence >= CONFIDENCE)
                        results.append({"image": path,
                                        "inliers": ransac_inliers(points0[keep],
                                                                 points1[keep], cv2, np),
                                        "matches": int(keep.sum())})
            respond({"results": results, "seconds": round(time.time() - started, 2)})
        elif op == "vpr":
            import hashlib
            from concurrent.futures import ThreadPoolExecutor
            model = None  # loaded only when some image still needs an embedding
            paths = [request.get("query")] + list(request.get("images") or [])
            cache_root = os.path.join(os.environ.get("XDG_CACHE_HOME")
                                      or CACHE_ROOT, "embeddings")
            os.makedirs(cache_root, exist_ok=True)

            def save_vector(target, array):
                """Write to a temporary name, then rename: a reader in another run never
                sees half a file, and a killed writer leaves only a stray temp file."""
                temp = f"{target}.{os.getpid()}.tmp"
                try:
                    with open(temp, "wb") as handle:
                        np.save(handle, array)
                    os.replace(temp, target)
                except OSError:
                    try:
                        os.remove(temp)
                    except OSError:
                        pass

            def cache_file(path):
                try:
                    stamp = os.path.getmtime(path)
                except OSError:
                    stamp = 0
                digest = hashlib.sha1(
                    f"{os.path.abspath(path)}:{stamp}".encode()).hexdigest()[:16]
                return os.path.join(cache_root, digest + ".npy")

            with ThreadPoolExecutor(thread_count()) as pool:  # threaded decode
                images = list(pool.map(lambda path: load_rgb(path, cv2), paths))
            vectors, todo = {}, []
            for i, image in enumerate(images):
                if image is None:
                    continue
                vector = vpr_memory.get(paths[i])
                if vector is None:
                    cached = cache_file(paths[i])
                    if os.path.exists(cached):
                        try:
                            vector = torch.from_numpy(np.load(cached)).to(device)
                            vpr_memory[paths[i]] = vector
                        except (ValueError, OSError, EOFError):
                            # a truncated file (a killed writer) is a miss, never a dead
                            # worker: a benchmark run (2026-12-11) lost a solve to one
                            vector = None
                if vector is not None:
                    vectors[i] = vector
                else:
                    todo.append((i, image))
            batch_size, start = VPR_BATCH, 0
            while start < len(todo):
                if model is None:
                    model = get_vpr()
                chunk = todo[start:start + batch_size]
                batch = torch.stack([vpr_tensor(image, torch, cv2, device)
                                     for _i, image in chunk])
                try:
                    with torch.no_grad(), torch.autocast(
                            device_type="cuda", dtype=torch.float16, enabled=amp):
                        out = model(batch).float()
                except RuntimeError:  # out of memory: halve and retry
                    if batch_size <= 8:
                        raise
                    batch_size //= 2
                    if device != "cpu":
                        torch.cuda.empty_cache()
                    continue
                out = out / out.norm(dim=-1, keepdim=True)
                for (i, _image), vector in zip(chunk, out):
                    vectors[i] = vector
                    vpr_memory[paths[i]] = vector
                    save_vector(cache_file(paths[i]), vector.detach().cpu().numpy())
                start += len(chunk)
            query_vector = vectors.get(0)
            similarities = []
            for i in range(1, len(paths)):
                vector = vectors.get(i)
                similarities.append(None if vector is None or query_vector is None
                                    else round(float((query_vector * vector).sum()), 4))
            if device != "cpu":
                # Item 2: drop the batch activations MegaLoc cached. Its
                # weights stay loaded until a roma op says vpr is finished.
                torch.cuda.empty_cache()
            respond({"similarities": similarities, "device": device})
        elif op == "roma":
            if query_path is None:
                respond({"error": "no query loaded"})
                continue
            if "vpr" in state and free_vpr_before_roma(request):
                # Item 2: the session's vpr work is done (tilesolve and
                # vmatch send every vpr op before the first roma op), so
                # MegaLoc goes before RoMa loads; get_vpr() reloads it if a
                # later vpr op arrives.
                model = None  # the loop variable still holds MegaLoc from the last vpr op
                state.pop("vpr")
                if device != "cpu":
                    torch.cuda.empty_cache()
            model = get_roma()
            results = []
            for path in request.get("images") or []:
                try:
                    image = load_rgb(path, cv2)
                    if image is None:
                        results.append({"image": path, "error": "cannot read image"})
                        continue
                    height, width = image.shape[:2]
                    torch.manual_seed(0)
                    warped, certainty = model.match(query_path, path, device=device)
                    flat_matches = warped.reshape(-1, 4)
                    flat_certainty = certainty.reshape(-1)
                    query_certainty = certainty[0][:, :certainty.shape[2] // 2]
                    fraction = float((query_certainty > 0.5).float().mean())
                    fraction90 = float((query_certainty > 0.9).float().mean())
                    mean_certainty = float(query_certainty.mean())
                    masked_fraction = fixed_fraction = None
                    if "query_segment" not in state:
                        state["query_segment"] = segment_path(query_path)
                    segment = state["query_segment"]
                    if segment is not None:
                        segmenter = get_segmenter()
                        names = [segmenter.config.id2label[i]
                                 for i in range(len(segmenter.config.id2label))]
                        drop = [names.index(label) for label in ("sky", "road")
                                if label in names]
                        grid_w, grid_h = segment["grid"]
                        classes = np.array(segment["classes"]).reshape(grid_h, grid_w)
                        height_c, width_c = query_certainty.shape
                        row_index = np.arange(height_c) * grid_h // height_c
                        col_index = np.arange(width_c) * grid_w // width_c
                        full = classes[row_index][:, col_index]
                        keep = ~np.isin(full, drop) if drop else np.ones_like(full, bool)
                        confident_map = (query_certainty > 0.5).cpu().numpy()
                        masked_fraction = float((confident_map & keep).sum()) / max(1, query_certainty.numel())
                        # Also without vegetation, bare ground and water: dense matches in
                        # foliage passed the 0.003 bar on a forest road 16 km from the true
                        # place (a development photo), so a decision may require matches on
                        # fixed things.
                        loose = [index for index, label in enumerate(names)
                                 if label.split(",")[0].strip().lower() in SOFT_CLASSES]
                        fixed_keep = ~np.isin(full, drop + loose)
                        fixed_fraction = float((confident_map & fixed_keep).sum()) / max(1, query_certainty.numel())
                    confident = flat_certainty > ROMA_CONFIDENCE
                    selected = flat_matches[confident]
                    certs = flat_certainty[confident]
                    if len(selected) > ROMA_SAMPLES:  # keep the most certain
                        order = torch.argsort(certs, descending=True, stable=True)[:ROMA_SAMPLES]
                        selected, certs = selected[order], certs[order]
                    results.append({
                        "image": path, "size": [width, height],
                        "points": [[round(float(v), 4) for v in row]
                                   for row in selected.detach().cpu().tolist()],
                        "confidence": [round(float(c), 4)
                                       for c in certs.detach().cpu().tolist()],
                        "certainty_fraction": round(fraction, 4),
                        "certainty_fraction_masked": (round(masked_fraction, 4)
                                                      if masked_fraction is not None else None),
                        "certainty_fraction_fixed": (round(fixed_fraction, 4)
                                                     if fixed_fraction is not None else None),
                        "certainty_frac90": round(fraction90, 4),
                        "certainty_mean": round(mean_certainty, 4),
                        "confident": int(confident.sum())})
                except Exception as exc:  # one bad pair must not kill the run
                    results.append({"image": path, "error": str(exc)})
            respond({"results": results, "device": device})
        elif op == "romav2":
            if query_path is None:
                respond({"error": "no query loaded"})
                continue
            if "romav2" not in state:
                from vismatch import get_matcher
                state["romav2"] = get_matcher("romav2", device=device)
            model = state["romav2"]
            query_image = load_rgb(query_path, cv2)
            if query_image is None:
                respond({"error": f"cannot read query image: {query_path}"})
                continue
            qh, qw = query_image.shape[:2]
            results = []
            for path in request.get("images") or []:
                try:
                    image = load_rgb(path, cv2)
                    if image is None:
                        results.append({"image": path, "error": "cannot read image"})
                        continue
                    ch, cw = image.shape[:2]
                    out = model(query_path, path)
                    points0 = out["matched_kpts0"]
                    points1 = out["matched_kpts1"]
                    confidence = out["matched_confidences"]
                    if confidence is None:
                        confidence = [1.0] * len(points0)
                    points = [[round(float(a[0]) / qw * 2 - 1, 4),
                               round(float(a[1]) / qh * 2 - 1, 4),
                               round(float(b[0]) / cw * 2 - 1, 4),
                               round(float(b[1]) / ch * 2 - 1, 4)]
                              for a, b in zip(points0, points1)]
                    results.append({
                        "image": path, "size": [cw, ch], "points": points,
                        "confidence": [round(float(c), 4) for c in confidence]})
                except Exception as exc:
                    results.append({"image": path, "error": str(exc)})
            respond({"results": results, "device": device})
        elif op == "segment":
            segmenter = get_segmenter()
            results = []
            for path in request.get("images") or []:
                entry = segment_path(path)
                results.append(entry or {"image": path, "error": "cannot read image"})
            respond({"results": results, "device": device,
                     "class_names": [segmenter.config.id2label[i]
                                     for i in range(len(segmenter.config.id2label))]})
        elif op == "close":
            respond({"ok": True})
            break
        else:
            respond({"error": f"unknown op: {op}"})


if __name__ == "__main__":
    main()
