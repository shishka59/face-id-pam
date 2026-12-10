#!/usr/bin/env python3
"""
Headless InsightFace (buffalo_l) PAM authentication helper & CLI.
Based on run.py, adapted for safe Linux PAM (pam_exec.so) integration:
- Strict fail-closed exit codes (0 = authenticated, 1 = fallback to password)
- Fast pre-flight exit before loading ML libs for SSH/remote/unenrolled users
- Precomputed normalized embeddings stored in /etc/faceid-pam/embeddings/
- Offline model directory (/opt/faceid-pam/models)
- Headless camera capture with timeout & silent stdout/stderr in PAM mode
"""

import argparse
import contextlib
import glob
import os
import sys
import syslog
import time
import zipfile
from collections import deque
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("FACEID_CONFIG", "/etc/faceid-pam/config.env"))

DEFAULTS = {
    "MODEL_DIR": "/opt/faceid-pam/models",
    "EMBEDDINGS_DIR": "/etc/faceid-pam/embeddings",
    "MODEL_NAME": "buffalo_l",
    "CAMERA": "auto",           # "auto", integer index ("0"), or path ("/dev/video0")
    "THRESHOLD": "0.50",        # cosine similarity threshold (0.45 - 0.60)
    "TIMEOUT": "5.0",           # max seconds before falling back to password
    "HOLD_SECONDS": "0.5",      # seconds of confirmed match required
    "MIN_HITS": "3",            # matches in last 5 frames
    "DET_SIZE": "320",          # 320 is fast & accurate for close-up webcam; 640 for distant
    "PROVIDER": "cpu",          # "cpu", "cuda", or "auto"
    "ABORT_IF_LID_CLOSED": "1", # skip camera if laptop lid is closed
    "SKIP_SERVICES": "sshd,system-remote-login,remote",
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.is_file():
        try:
            for raw in CONFIG_PATH.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
        except OSError:
            pass
    return cfg


def log_syslog(msg: str, level: int = syslog.LOG_INFO) -> None:
    try:
        syslog.openlog("faceid-pam", syslog.LOG_PID, syslog.LOG_AUTH)
        syslog.syslog(level, msg)
        syslog.closelog()
    except Exception:
        pass


def is_lid_closed() -> bool:
    for path in glob.glob("/proc/acpi/button/lid/*/state"):
        try:
            if "closed" in Path(path).read_text(encoding="utf-8").lower():
                return True
        except OSError:
            pass
    return False


def is_remote_session(cfg: dict) -> bool:
    service = os.environ.get("PAM_SERVICE", "").strip()
    skip_services = {s.strip() for s in cfg["SKIP_SERVICES"].split(",") if s.strip()}
    if service and service in skip_services:
        return True
    if os.environ.get("PAM_RHOST", "").strip():
        return True
    for var in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"):
        if os.environ.get(var, "").strip():
            return True
    return False


def embedding_path(cfg: dict, username: str) -> Path:
    # Restrict username to safe filename characters
    safe_user = "".join(c for c in username if c.isalnum() or c in "._-")
    if not safe_user or safe_user != username or safe_user in (".", ".."):
        raise ValueError(f"Invalid username: {username!r}")
    return Path(cfg["EMBEDDINGS_DIR"]) / f"{safe_user}.npy"


@contextlib.contextmanager
def silence_stdio(enabled: bool):
    if not enabled:
        yield
        return
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_stdout = os.dup(1)
    saved_stderr = os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(saved_stdout)
        os.close(saved_stderr)
        os.close(devnull_fd)


def build_providers(provider_mode: str) -> list[str]:
    mode = provider_mode.lower()
    if mode == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if mode == "auto":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def init_face_app(cfg: dict, quiet: bool = False):
    os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
    with silence_stdio(quiet):
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        ort.set_default_logger_severity(3)
        providers = build_providers(cfg["PROVIDER"])
        det_size = int(cfg["DET_SIZE"])
        model_dir = cfg["MODEL_DIR"]
        os.makedirs(model_dir, exist_ok=True)

        app = FaceAnalysis(
            name=cfg["MODEL_NAME"],
            root=model_dir,
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
        app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))
        return app


def open_camera(camera_spec: str, quiet: bool = False):
    with silence_stdio(quiet):
        import cv2

        candidates = []
        if camera_spec.lower() == "auto":
            for path in sorted(glob.glob("/dev/video*")):
                candidates.append(path)
            if not candidates:
                candidates = [0, 1]
        elif camera_spec.isdigit():
            candidates = [int(camera_spec)]
        else:
            candidates = [camera_spec]

        for cand in candidates:
            cap = cv2.VideoCapture(cand, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(cand)
            if cap.isOpened():
                # Verify it actually returns a frame (skips V4L2 metadata nodes like /dev/video1)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    return cap, cand
            cap.release()
        return None, None


def normalize_vec(vec):
    import numpy as np

    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def load_reference_embeddings(path: Path):
    import numpy as np

    arr = np.load(str(path))
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def verify_user(cfg: dict, username: str, verbose: bool = False) -> bool:
    import numpy as np

    emb_file = embedding_path(cfg, username)
    if not emb_file.is_file():
        if verbose:
            print(f"[!] Нет сохранённого лица для пользователя '{username}' ({emb_file})")
        return False

    refs = load_reference_embeddings(emb_file)
    # Also include normalized centroid of all enrolled samples (as in run.py)
    centroid = normalize_vec(np.mean(refs, axis=0)).reshape(1, -1)
    gallery = np.vstack([refs, centroid])

    threshold = float(cfg["THRESHOLD"])
    timeout = float(cfg["TIMEOUT"])
    hold_seconds = float(cfg["HOLD_SECONDS"])
    min_hits = int(cfg["MIN_HITS"])

    t_start = time.monotonic()
    app = init_face_app(cfg, quiet=not verbose)
    cap, cam_used = open_camera(cfg["CAMERA"], quiet=not verbose)
    if cap is None:
        msg = f"Camera unavailable (CAMERA={cfg['CAMERA']})"
        log_syslog(msg, syslog.LOG_WARNING)
        if verbose:
            print(f"[!] {msg}")
        return False

    if verbose:
        print(f"[*] Камера: {cam_used} | Порог: {threshold} | Таймаут: {timeout}s")

    buf = deque(maxlen=5)
    t_match_start = None
    best_seen = -1.0

    try:
        while (time.monotonic() - t_start) < timeout:
            with silence_stdio(not verbose):
                ok, frame = cap.read()
            if not ok or frame is None:
                continue

            with silence_stdio(not verbose):
                faces = app.get(frame)

            matched = False
            score = -1.0
            if faces:
                # Take largest face in frame (same logic as run.py)
                face = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                emb = normalize_vec(face.normed_embedding)
                score = float(np.max(gallery @ emb))
                best_seen = max(best_seen, score)
                if score >= threshold:
                    matched = True

            buf.append(matched)
            confirmed_now = buf.count(True) >= min_hits

            if confirmed_now:
                if t_match_start is None:
                    t_match_start = time.monotonic()
                if (time.monotonic() - t_match_start) >= hold_seconds:
                    elapsed = time.monotonic() - t_start
                    log_syslog(
                        f"Face authenticated user={username} score={score:.3f} time={elapsed:.2f}s"
                    )
                    if verbose:
                        print(f"[OK] Лицо подтверждено! score={score:.3f}, время={elapsed:.2f}s")
                    return True
            else:
                t_match_start = None

            if verbose:
                state = "MATCH" if matched else "NO"
                print(f"    frame: {state:5s} | score={score:.3f} | hits={buf.count(True)}/5")
    finally:
        cap.release()

    elapsed = time.monotonic() - t_start
    log_syslog(
        f"Face auth failed/timeout user={username} best_score={best_seen:.3f} time={elapsed:.2f}s"
    )
    if verbose:
        print(f"[FAIL] Таймаут ({elapsed:.2f}s). Лучший score={best_seen:.3f} (порог {threshold})")
    return False


def cmd_auth(cfg: dict) -> int:
    # Fast fail-closed pre-flight checks BEFORE importing heavy libraries
    try:
        user = os.environ.get("PAM_USER", "").strip()
        if not user:
            return 1
        if is_remote_session(cfg):
            return 1
        if cfg.get("ABORT_IF_LID_CLOSED", "1") in ("1", "true", "yes", "on") and is_lid_closed():
            log_syslog(f"Skipping face auth for {user}: lid is closed")
            return 1
        if not embedding_path(cfg, user).is_file():
            return 1
        return 0 if verify_user(cfg, user, verbose=False) else 1
    except Exception as exc:
        log_syslog(f"Unhandled error in faceid-pam: {exc}", syslog.LOG_ERR)
        return 1


def cmd_enroll(cfg: dict, username: str, samples: int, append: bool) -> int:
    import numpy as np

    out_path = embedding_path(cfg, username)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[*] Загрузка модели {cfg['MODEL_NAME']}...")
    app = init_face_app(cfg, quiet=False)
    cap, cam_used = open_camera(cfg["CAMERA"], quiet=False)
    if cap is None:
        print(f"[!] Не удалось открыть камеру (CAMERA={cfg['CAMERA']})")
        return 1

    print(f"[*] Камера: {cam_used}. Смотрите в камеру (нужно {samples} удачных кадров)...")
    collected = []
    deadline = time.monotonic() + 30.0

    try:
        # Warm-up a few frames for auto-exposure
        for _ in range(5):
            cap.read()
            time.sleep(0.05)

        while len(collected) < samples and time.monotonic() < deadline:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            faces = app.get(frame)
            if not faces:
                print("    Лицо не найдено, посмотрите прямо в камеру...")
                time.sleep(0.3)
                continue
            face = max(
                faces,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            )
            emb = normalize_vec(face.normed_embedding)
            collected.append(emb)
            print(f"    [+] Снимок {len(collected)}/{samples} захвачен (слегка поверните голову для следующего)")
            time.sleep(0.45)
    finally:
        cap.release()

    if not collected:
        print("[!] Не удалось захватить ни одного лица.")
        return 1

    new_embs = np.stack(collected, axis=0).astype(np.float32)
    if append and out_path.is_file():
        old_embs = load_reference_embeddings(out_path)
        all_embs = np.vstack([old_embs, new_embs])
    else:
        all_embs = new_embs

    np.save(str(out_path), all_embs)
    os.chmod(out_path, 0o644)
    print(f"[OK] Сохранено {len(all_embs)} эмбеддингов для '{username}' -> {out_path}")
    return 0


def cmd_import_photos(cfg: dict, username: str, source_dir: str, append: bool) -> int:
    import cv2
    import numpy as np

    src = Path(source_dir)
    if not src.is_dir():
        print(f"[!] Папка не найдена: {src}")
        return 1

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in sorted(src.iterdir()) if p.is_file() and p.suffix.lower() in exts]
    if not images:
        print(f"[!] В папке {src} не найдено изображений ({', '.join(sorted(exts))})")
        return 1

    app = init_face_app(cfg, quiet=False)
    collected = []
    for img_path in images:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            continue
        faces = app.get(img)
        if faces:
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            collected.append(normalize_vec(face.normed_embedding))
            print(f"    [+] {img_path.name}: лицо добавлено")
        else:
            print(f"    [-] {img_path.name}: лицо не найдено")

    if not collected:
        print("[!] Ни на одном фото не найдено лицо.")
        return 1

    out_path = embedding_path(cfg, username)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_embs = np.stack(collected, axis=0).astype(np.float32)
    if append and out_path.is_file():
        all_embs = np.vstack([load_reference_embeddings(out_path), new_embs])
    else:
        all_embs = new_embs

    np.save(str(out_path), all_embs)
    os.chmod(out_path, 0o644)
    print(f"[OK] Импортировано {len(collected)} фото для '{username}' -> {out_path}")
    return 0


def cmd_import_zip_xlsx(cfg: dict, username: str, operator: str, project_dir: str) -> int:
    """Import reference photos in the original run.py format (фото.zip + *.xlsx)."""
    import cv2
    import numpy as np
    import pandas as pd

    base = Path(project_dir)
    folder = base / "known_faces"
    zip_path = base / "фото.zip"
    if (not folder.is_dir() or not any(folder.iterdir())) and zip_path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(folder)

    xlsx_files = list(base.glob("*.xlsx")) + list(base.glob("*.XLSX"))
    if not xlsx_files or not folder.is_dir():
        print(f"[!] Нужны *.xlsx и known_faces/ (или фото.zip) в {base}")
        return 1

    df = pd.read_excel(xlsx_files[0], header=None, names=["file", "fam"])
    files_dict = {f.name.lower().replace(" ", ""): f for f in folder.iterdir() if f.is_file()}
    app = init_face_app(cfg, quiet=False)

    collected = []
    for _, row in df.iterrows():
        fam = str(row["fam"]).strip()
        if fam != operator:
            continue
        key = str(row["file"]).strip().lower().replace(" ", "")
        real = files_dict.get(key)
        if real is None:
            print(f"    [-] Файл не найден: {row['file']}")
            continue
        data = np.fromfile(str(real), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            continue
        faces = app.get(img)
        if faces:
            collected.append(normalize_vec(faces[0].normed_embedding))
            print(f"    [+] {real.name}: лицо добавлено")

    if not collected:
        print(f"[!] Не найдено лиц для оператора '{operator}'")
        return 1

    out_path = embedding_path(cfg, username)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), np.stack(collected, axis=0).astype(np.float32))
    os.chmod(out_path, 0o644)
    print(f"[OK] Импортировано {len(collected)} фото оператора '{operator}' -> '{username}' ({out_path})")
    return 0


def cmd_check_cameras() -> int:
    import cv2

    devs = sorted(glob.glob("/dev/video*"))
    if not devs:
        print("Видеоустройства /dev/video* не найдены.")
        return 1
    found = False
    for dev in devs:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  [OK] {dev} ({w}x{h})")
            found = True
        else:
            print(f"  [--] {dev} (не видеопоток / metadata)")
    return 0 if found else 1


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="faceid-pam", description="InsightFace PAM authenticator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("auth", help="Run PAM authentication (uses PAM_USER env var)")
    sub.add_parser("download-model", help="Pre-download InsightFace model to MODEL_DIR")
    sub.add_parser("cameras", help="Probe available /dev/video* cameras")
    sub.add_parser("list", help="List enrolled users")

    p_enroll = sub.add_parser("enroll", help="Enroll a Linux user via webcam")
    p_enroll.add_argument("username", help="Linux username")
    p_enroll.add_argument("-n", "--samples", type=int, default=5, help="Number of captures (default: 5)")
    p_enroll.add_argument("--append", action="store_true", help="Append to existing face samples")

    p_imp = sub.add_parser("import-photos", help="Enroll a Linux user from a directory of images")
    p_imp.add_argument("username", help="Linux username")
    p_imp.add_argument("dir", help="Directory with face photos")
    p_imp.add_argument("--append", action="store_true", help="Append to existing face samples")

    p_zip = sub.add_parser("import-xlsx", help="Import from original run.py format (фото.zip + *.xlsx)")
    p_zip.add_argument("username", help="Target Linux username")
    p_zip.add_argument("operator", help="Operator name in xlsx")
    p_zip.add_argument("dir", help="Directory containing фото.zip / known_faces and *.xlsx")

    p_test = sub.add_parser("test", help="Test live face verification for a user")
    p_test.add_argument("username", nargs="?", default=os.environ.get("SUDO_USER") or os.environ.get("USER", ""))

    p_rm = sub.add_parser("remove", help="Remove enrolled face data for a user")
    p_rm.add_argument("username", help="Linux username")

    args = parser.parse_args()

    if args.cmd == "auth":
        return cmd_auth(cfg)
    if args.cmd == "download-model":
        init_face_app(cfg, quiet=False)
        print(f"[OK] Модель '{cfg['MODEL_NAME']}' готова в {cfg['MODEL_DIR']}")
        return 0
    if args.cmd == "cameras":
        return cmd_check_cameras()
    if args.cmd == "list":
        emb_dir = Path(cfg["EMBEDDINGS_DIR"])
        if not emb_dir.is_dir():
            print("Нет зарегистрированных пользователей.")
            return 0
        files = sorted(emb_dir.glob("*.npy"))
        if not files:
            print("Нет зарегистрированных пользователей.")
            return 0
        import numpy as np
        for f in files:
            arr = np.load(str(f))
            count = 1 if arr.ndim == 1 else arr.shape[0]
            print(f"  - {f.stem} ({count} образц.)")
        return 0
    if args.cmd == "enroll":
        return cmd_enroll(cfg, args.username, args.samples, args.append)
    if args.cmd == "import-photos":
        return cmd_import_photos(cfg, args.username, args.dir, args.append)
    if args.cmd == "import-xlsx":
        return cmd_import_zip_xlsx(cfg, args.username, args.operator, args.dir)
    if args.cmd == "test":
        if not args.username:
            print("[!] Укажите имя пользователя: faceid-pam test <username>")
            return 1
        return 0 if verify_user(cfg, args.username, verbose=True) else 1
    if args.cmd == "remove":
        path = embedding_path(cfg, args.username)
        if path.is_file():
            path.unlink()
            print(f"[OK] Удалено: {path}")
            return 0
        print(f"[!] Не найдено: {path}")
        return 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
