"""Configuracion y motor de deteccion del sistema de parqueo."""

import hashlib
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CONFIG_PATH = BASE / "data" / "parking_config.json"
SETTINGS_PATH = BASE / "data" / "settings.json"
RESULTS = BASE / "results"
LAST_STATE_PATH = RESULTS / "last_state.json"
CAMERA_SNAPSHOTS = RESULTS / "camera_snapshots"
CAMERA_ANALYSIS_INTERVAL_S = 2 * 60
CAMERA_SNAPSHOT_RETENTION_DAYS = 7

DEFAULT_SETTINGS = {
    "analysis_interval_s": CAMERA_ANALYSIS_INTERVAL_S,
    "force_refresh_s": 60,
    "change_threshold": 3.0,
    "confirm_frames": 2,
    # YOLO COCO reconoce vehiculos en tomas oblicuas y desde arriba.
    # Se descarga solo la primera vez a la carpeta models/ (necesita: pip install ultralytics)
    "yolo_enabled": True,
    "yolo_model": "yolo11m.pt",
    "yolo_target_px": 38,  # escala objetivo solo para modelos -obb
    "yolo_scales": 2,  # cantidad de escalas solo para modelos -obb
    "yolo_conf": 0.25,  # confianza para dar un vehiculo por detectado
    "yolo_conf_weak": 0.08,  # detecciones debiles: cuentan si OpenCV las confirma
    "yolo_overlap": 0.25,  # cuanto debe solaparse el vehiculo con el espacio
    # Filtro de sombras: descarta detecciones con apariencia de sombra
    "shadow_filter": True,
    "shadow_p50": 0.60,  # sombra si su brillo medio es < 60% del asfalto iluminado...
    "shadow_edge": 0.035,  # ...y casi no tiene bordes por dentro
    "shadow_keep_conf": 0.85,  # una deteccion con esta confianza o mas nunca se descarta
    "opencv_rescue": False,  # True = OpenCV puede marcar ocupado sin que YOLO vea el vehiculo
}


SETTINGS_VERSION = 6
# Ajustes del motor de deteccion: si el archivo viene de una version anterior se restablecen
ENGINE_KEYS = [
    "yolo_enabled",
    "yolo_model",
    "yolo_target_px",
    "yolo_scales",
    "yolo_conf",
    "yolo_conf_weak",
    "yolo_overlap",
    "shadow_filter",
    "shadow_p50",
    "shadow_edge",
    "shadow_keep_conf",
    "opencv_rescue",
]


def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    migrate = False
    if SETTINGS_PATH.exists():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            s.update(saved)
            if saved.get("settings_version", 0) < SETTINGS_VERSION:
                for k in ENGINE_KEYS:  # valores viejos de otras versiones
                    s[k] = DEFAULT_SETTINGS[k]
                migrate = True
            for key in (
                "ollama_url",
                "model",
                "api_key",
                "send_montage",
                "spaces_per_request",
                "fallback_opencv",
                "cloud_retry_s",
                "motor",
                "auto_ollama_max",
            ):
                if key in s:
                    del s[key]
                    migrate = True
        except Exception:
            pass
    else:
        migrate = True
    if s.get("analysis_interval_s") != CAMERA_ANALYSIS_INTERVAL_S:
        s["analysis_interval_s"] = CAMERA_ANALYSIS_INTERVAL_S
        migrate = True
    s["settings_version"] = SETTINGS_VERSION
    if migrate:
        try:
            SETTINGS_PATH.parent.mkdir(exist_ok=True)
            SETTINGS_PATH.write_text(json.dumps(s, indent=2), encoding="utf-8")
        except Exception:
            pass
    return s


SETTINGS = load_settings()
LIVE_DISPLAY_FPS = 20


def _scaled_points(sp: dict, w: int, h: int, config: dict) -> np.ndarray:
    refw = config.get("reference_width", w)
    refh = config.get("reference_height", h)
    pts = np.array(sp["points"], np.float32)
    pts[:, 0] *= w / refw
    pts[:, 1] *= h / refh
    return pts.astype(np.int32)


def _save_camera_snapshot(frame: np.ndarray) -> Path:
    CAMERA_SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = CAMERA_SNAPSHOTS / f"camera_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"No se pudo guardar la captura: {path}")

    cutoff = time.time() - CAMERA_SNAPSHOT_RETENTION_DAYS * 24 * 60 * 60
    for old_path in CAMERA_SNAPSHOTS.glob("camera_*.jpg"):
        if old_path.stat().st_mtime < cutoff:
            old_path.unlink()
    return path


def _put_label(img, text, org, scale, fg, bg, thick=2):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x - 3, y - th - 4), (x + tw + 3, y + base), bg, -1)
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA
    )


BASELINE_PATH = BASE / "data" / "baseline.json"
GRID = 32


def _color_name(h: float, s: float, v: float) -> str:
    if v < 55:
        return "negro"
    if s < 45:
        return "blanco" if v > 185 else ("plateado" if v > 120 else "gris")
    if h < 8 or h > 168:
        return "rojo"
    if h < 20:
        return "naranja" if v > 110 else "cafe"
    if h < 35:
        return "amarillo"
    if h < 85:
        return "verde"
    if h < 135:
        return "azul"
    return "otro"


def _compute_features(frame: np.ndarray, spaces: list, config: dict) -> dict:
    h, w = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 130)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    out = {}
    for sp in spaces:
        pts = _scaled_points(sp, w, h, config)
        x0, y0 = np.maximum(pts.min(axis=0), 0)
        x1, y1 = np.minimum(pts.max(axis=0) + 1, [w, h])
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [pts - np.array([x0, y0])], 255)
        k = int(0.12 * min(x1 - x0, y1 - y0)) * 2 + 1  # evita las lineas pintadas
        m = cv2.erode(m, np.ones((k, k), np.uint8))
        sel = m > 0
        if sel.sum() < 30:
            continue
        g = gray[y0:y1, x0:x1]
        vals = g[sel].astype(np.float32)
        mean = float(vals.mean())
        tile = g.astype(np.float32).copy()
        tile[~sel] = mean
        tile = cv2.resize(tile, (GRID, GRID), interpolation=cv2.INTER_AREA)
        cx0, cx1 = x0 + (x1 - x0) // 4, x1 - (x1 - x0) // 4  # zona central: techo
        cy0, cy1 = y0 + (y1 - y0) // 4, y1 - (y1 - y0) // 4
        hsv_med = np.median(hsv[cy0:cy1, cx0:cx1].reshape(-1, 3), axis=0)
        sat = hsv[y0:y1, x0:x1, 1][sel].astype(np.float32)
        out[sp["id"]] = {
            "g": vals,
            "s": sat,
            "cx": float(pts[:, 0].mean()),
            "cy": float(pts[:, 1].mean()),
            "mean": mean,
            "std": float(vals.std()),
            "edge": float((edges[y0:y1, x0:x1][sel] > 0).mean()),
            "tile": tile,
            "hsv": hsv_med,
        }
    return out


class BaselineStore:
    """Guarda la apariencia de los espacios vacios para comparaciones locales."""

    def __init__(self):
        self.data, self.sig, self.dirty, self.last_save = {}, None, False, 0.0

    def _signature(self, spaces, config) -> str:
        raw = json.dumps(
            [[s["id"], s["points"]] for s in spaces]
            + [config.get("reference_width"), config.get("reference_height")]
        )
        return hashlib.md5(raw.encode()).hexdigest()

    def sync(self, spaces, config):
        sig = self._signature(spaces, config)
        if sig == self.sig:
            return
        self.sig, self.data = sig, {}
        try:
            saved = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
            if saved.get("sig") == sig:
                for sid, d in saved["spaces"].items():
                    self.data[sid] = {
                        "mean": d["mean"],
                        "edge": d["edge"],
                        "tile": np.array(d["tile"], np.float32).reshape(GRID, GRID),
                    }
        except Exception:
            pass

    def learn(self, feats: dict, free_ids):
        for sid in free_ids:
            f = feats.get(sid)
            if f is None:
                continue
            b = self.data.get(sid)
            a = 1.0 if b is None else 0.25
            if b is None:
                self.data[sid] = {
                    "mean": f["mean"],
                    "edge": f["edge"],
                    "tile": f["tile"].copy(),
                }
            else:
                b["mean"] += a * (f["mean"] - b["mean"])
                b["edge"] += a * (f["edge"] - b["edge"])
                b["tile"] += a * (f["tile"] - b["tile"])
            self.dirty = True
        if self.dirty and time.time() - self.last_save > 30:
            self.save()

    def save(self):
        try:
            BASELINE_PATH.parent.mkdir(exist_ok=True)
            BASELINE_PATH.write_text(
                json.dumps(
                    {
                        "sig": self.sig,
                        "spaces": {
                            sid: {
                                "mean": d["mean"],
                                "edge": d["edge"],
                                "tile": np.round(d["tile"])
                                .astype(int)
                                .ravel()
                                .tolist(),
                            }
                            for sid, d in self.data.items()
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.dirty, self.last_save = False, time.time()
        except Exception:
            pass


BASELINE = BaselineStore()


# ──────────────────────────────────────────────
#  YOLO: decide si hay un vehiculo en cada espacio (OpenCV ayuda)
# ──────────────────────────────────────────────
YOLO = {"model": None, "failed": False, "why": "", "name": "", "aerial": False}
VEHICLE_DOTA = {10: "auto", 9: "camion"}  # small / large vehicle (modelo aereo)
VEHICLE_COCO = {2: "auto", 3: "moto", 5: "bus", 7: "camion"}  # modelo normal
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{}"


def _ensure_weights(name: str) -> Path:
    """Busca el modelo en models/ y, si no esta, lo descarga una sola vez."""
    for c in (Path(name), BASE / name, BASE / "models" / name):
        if c.is_file() and c.stat().st_size > 1_000_000:
            return c
    dest = BASE / "models" / Path(name).name
    try:
        dest.parent.mkdir(exist_ok=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(
            WEIGHTS_URL.format(dest.name), timeout=90
        ) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        if tmp.stat().st_size < 1_000_000:
            raise RuntimeError("descarga incompleta")
        tmp.replace(dest)
        return dest
    except Exception as e:
        raise RuntimeError(f"no se pudo descargar {dest.name} ({str(e)[:60]})")


def _load_yolo():
    if YOLO["failed"] or not SETTINGS.get("yolo_enabled", True):
        return None
    if YOLO["model"] is not None:
        return YOLO["model"]
    try:
        from ultralytics import YOLO as _YOLO
    except Exception:
        YOLO["failed"], YOLO["why"] = (
            True,
            "falta instalar ultralytics (pip install ultralytics)",
        )
        return None
    try:
        path = _ensure_weights(str(SETTINGS.get("yolo_model", "yolo11m.pt")))
        model = _YOLO(str(path))
        YOLO.update(
            model=model,
            name=Path(path).name,
            aerial=(getattr(model, "task", "") == "obb"),
        )
    except Exception as e:
        YOLO["failed"], YOLO["why"] = True, str(e)[:110]
        return None
    return YOLO["model"]


def _stall_long_side(shape, spaces, config):
    h, w = shape[:2]
    sides = []
    for sp in spaces or []:
        (_, _), (rw, rh), _ = cv2.minAreaRect(
            _scaled_points(sp, w, h, config).astype(np.float32)
        )
        sides.append(max(rw, rh))
    return float(np.median(sides)) if sides else None


def detect_vehicles(frame: np.ndarray, spaces=None, config=None):
    """Lista de {'poly','box','type','conf'} o None si YOLO no esta disponible.
    El modelo aereo se entreno con carros pequenos (~30-50 px): se reduce la imagen
    segun el tamano de los espacios para que los carros queden a esa escala."""
    model = _load_yolo()
    if model is None:
        return None
    h, w = frame.shape[:2]
    lo = float(SETTINGS.get("yolo_conf_weak", 0.08))
    scales, kw = [1.0], {}
    if YOLO["aerial"]:
        long_side = _stall_long_side(frame.shape, spaces, config) or 0.33 * min(h, w)
        target = float(SETTINGS.get("yolo_target_px", 38))
        mults = [1.0] if int(SETTINGS.get("yolo_scales", 2)) <= 1 else [0.8, 1.25]
        scales = [min(1.0, target * m / long_side) for m in mults]
    else:
        kw = {"classes": list(VEHICLE_COCO)}
    dets = []
    try:
        for s in scales:
            x = (
                cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                if s < 0.999
                else frame
            )
            imgsz = int(np.clip(round(max(x.shape[:2]) / 32) * 32, 320, 1280))
            res = model.predict(
                x, imgsz=imgsz, conf=lo, device="cpu", verbose=False, **kw
            )[0]
            if YOLO["aerial"]:
                if res.obb is None:
                    continue
                for pts, c, cf in zip(
                    res.obb.xyxyxyxy.cpu().numpy(), res.obb.cls, res.obb.conf
                ):
                    if int(c) in VEHICLE_DOTA:
                        dets.append((pts / s, VEHICLE_DOTA[int(c)], float(cf)))
            else:
                for b in res.boxes:
                    x1, y1, x2, y2 = [float(v) / s for v in b.xyxy[0].tolist()]
                    dets.append(
                        (
                            np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]),
                            VEHICLE_COCO[int(b.cls[0])],
                            float(b.conf[0]),
                        )
                    )
    except Exception as e:
        YOLO["failed"], YOLO["why"] = True, f"YOLO fallo ({str(e)[:70]})"
        return None
    if not dets:
        return []
    boxes = [
        [
            float(p[:, 0].min()),
            float(p[:, 1].min()),
            float(np.ptp(p[:, 0])),
            float(np.ptp(p[:, 1])),
        ]
        for p, _, _ in dets
    ]
    keep = cv2.dnn.NMSBoxes(boxes, [d[2] for d in dets], 0.0, 0.45)
    out = []
    for i in np.array(keep).flatten():
        p, t, cf = dets[int(i)]
        out.append(
            {
                "poly": p,
                "box": (
                    float(p[:, 0].min()),
                    float(p[:, 1].min()),
                    float(p[:, 0].max()),
                    float(p[:, 1].max()),
                ),
                "type": t,
                "conf": cf,
            }
        )
    return out


def _drop_shadows(
    frame: np.ndarray, spaces: list, config: dict, vehicles: list
) -> list:
    """Quita las detecciones que en realidad son SOMBRAS de carros: mucho mas oscuras que el asfalto
    iluminado y casi sin bordes por dentro (un carro tiene vidrios, techo, detalles)."""
    if not vehicles or not SETTINGS.get("shadow_filter", True):
        return vehicles
    h, w = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv_s = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1]
    edges = cv2.Canny(gray, 40, 120)
    cov = np.zeros((h, w), np.uint8)
    for v in vehicles:
        cv2.fillPoly(cov, [v["poly"].astype(np.int32)], 1)
    meds = []  # asfalto iluminado: espacios sin deteccion
    for sp in spaces:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [_scaled_points(sp, w, h, config)], 1)
        m &= 1 - cov
        if m.sum() > 400:
            meds.append(float(np.median(gray[m > 0])))
    level = (
        float(np.percentile(meds, 80))
        if len(meds) >= 2
        else float(np.percentile(gray, 60))
    )
    keep, p50_max = [], float(SETTINGS.get("shadow_p50", 0.60))
    edge_max, keep_conf = float(SETTINGS.get("shadow_edge", 0.035)), float(
        SETTINGS.get("shadow_keep_conf", 0.85)
    )
    for v in vehicles:
        poly = v["poly"].astype(np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly], 255)
        k = max(3, int(0.12 * min(np.ptp(poly[:, 0]), np.ptp(poly[:, 1]))) * 2 + 1)
        core = cv2.erode(m, np.ones((k, k), np.uint8)) > 0
        if core.sum() < 30 or v["conf"] >= keep_conf:
            keep.append(v)
            continue
        g = gray[core].astype(np.float32) / max(level, 1.0)
        shadow = (
            float(np.median(g)) < p50_max
            and float((edges[core] > 0).mean()) < edge_max
            and float(hsv_s[core].mean()) / 255 < 0.20
        )
        if not shadow:
            keep.append(v)
    return keep


def _assign_vehicles(spaces: list, config: dict, shape, vehicles: list) -> dict:
    """Cada vehiculo se asigna al espacio con el que mas se solapa."""
    h, w = shape[:2]
    polys = {sp["id"]: _scaled_points(sp, w, h, config) for sp in spaces}
    areas = {
        sid: max(1.0, float(cv2.contourArea(p.astype(np.float32))))
        for sid, p in polys.items()
    }
    ov = float(SETTINGS.get("yolo_overlap", 0.25))
    hits = {}

    def put(sid, v):
        if sid not in hits or v["conf"] > hits[sid]["conf"]:
            hits[sid] = v

    for v in vehicles:
        x1, y1, x2, y2 = v["box"]
        dpoly = v["poly"].astype(np.int32)
        darea = max(1.0, float(cv2.contourArea(v["poly"].astype(np.float32))))
        cand = []
        for sid, p in polys.items():
            px0, py0 = p.min(axis=0)
            px1, py1 = p.max(axis=0)
            ix0, iy0 = int(max(px0, x1)), int(max(py0, y1))
            ix1, iy1 = int(min(px1, x2)) + 1, int(min(py1, y2)) + 1
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            off = np.array([ix0, iy0])
            ms = np.zeros((iy1 - iy0, ix1 - ix0), np.uint8)
            md = np.zeros_like(ms)
            cv2.fillPoly(ms, [p - off], 1)
            cv2.fillPoly(md, [dpoly - off], 1)
            cand.append((float((ms & md).sum()), sid))
        if not cand:
            continue
        cand.sort(reverse=True)
        best_i, best_sid = cand[0]
        if best_i / areas[best_sid] >= ov or best_i / darea >= 0.4:
            put(best_sid, v)
        for i, sid in cand[1:]:
            if i / areas[sid] >= 0.45:
                put(sid, v)
    return hits


def _asphalt_dev(feats: dict, skip=()):
    """Consenso: aprende como se ve el ASFALTO de este parqueo con los espacios mas lisos
    y mide, por espacio, que fraccion de pixeles NO parece asfalto. None si no hay modelo fiable
    (por ejemplo, si casi todos los espacios estan ocupados)."""
    ids = sorted((i for i in feats if i not in skip), key=lambda i: feats[i]["std"])
    if len(ids) < 3:
        return None
    ref_ids = ids[: max(3, int(0.2 * len(ids)))]
    if float(np.median([feats[i]["std"] for i in ref_ids])) > 18:
        return None  # los "mas lisos" ya tienen textura de carro
    pool = np.concatenate([feats[i]["g"] for i in ref_ids])
    mu = float(np.median(pool))
    sig = max(6.0, 1.4826 * float(np.median(np.abs(pool - mu))))
    s_ref = float(np.median(np.concatenate([feats[i]["s"] for i in ref_ids])))
    thr = max(3 * sig, 22.0)

    def devs(mu_of):
        return {
            i: float(((np.abs(f["g"] - mu_of(i)) > thr) | (f["s"] > s_ref + 60)).mean())
            for i, f in feats.items()
        }

    d1 = devs(lambda i: mu)
    free = [i for i, d in d1.items() if d < 0.15]
    if len(free) < 4:
        return d1
    med = {
        i: float(np.median(feats[i]["g"])) for i in free
    }  # luz local: vecinos vacios mas cercanos

    def local_mu(i):
        c = feats[i]
        near = sorted(
            (j for j in free if j != i),
            key=lambda j: (feats[j]["cx"] - c["cx"]) ** 2
            + (feats[j]["cy"] - c["cy"]) ** 2,
        )[:6]
        return float(np.median([med[j] for j in near])) if near else mu

    return devs(local_mu)


def local_analyze(frame: np.ndarray, spaces: list, config: dict, feats=None):
    """YOLO decide si hay un vehiculo en el espacio; OpenCV ayuda:
    - ajusta la escala de la imagen para YOLO segun el tamano de los espacios,
    - confirma detecciones debiles, descarta las falsas sobre asfalto limpio,
    - aporta el color y compara contra la linea base automatica del lugar.
    Devuelve (raw, motor): 'yolo' (YOLO+OpenCV) u 'opencv' (si YOLO no esta disponible).
    """
    BASELINE.sync(spaces, config)
    feats = feats or _compute_features(frame, spaces, config)
    vehicles = detect_vehicles(frame, spaces, config)  # None = YOLO no disponible
    if vehicles:
        vehicles = _drop_shadows(frame, spaces, config, vehicles)
    hi = float(SETTINGS.get("yolo_conf", 0.25))
    strong = [v for v in (vehicles or []) if v["conf"] >= hi]
    weak = [v for v in (vehicles or []) if v["conf"] < hi]
    hits = _assign_vehicles(spaces, config, frame.shape, strong) if strong else {}
    whits = _assign_vehicles(spaces, config, frame.shape, weak) if weak else {}
    dev = _asphalt_dev(feats, skip=set(hits)) if feats else None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if feats:
        stds = [f["std"] for f in feats.values()]
        edges = [f["edge"] for f in feats.values()]
        thr_std = min(max(18.0, 2.5 * float(np.percentile(stds, 20))), 30.0)
        thr_edge = min(max(0.02, 3 * float(np.percentile(edges, 20))), 0.035)
    raw, learn_ids = {}, []
    for sp in spaces:
        sid = sp["id"]
        f, b = feats.get(sid), BASELINE.data.get(sid)
        hit, wh = hits.get(sid), whits.get(sid)
        d = dev.get(sid) if dev else None
        if f is None and hit is None and wh is None:
            continue
        # evidencia de OpenCV (sin YOLO)
        cv_occ, cv_sure = False, False
        if f is not None and b is not None:
            d_struct = float(
                np.abs((f["tile"] - f["mean"]) - (b["tile"] - b["mean"])).mean()
            )
            cv_occ = (
                d_struct > 9
                or f["edge"] - b["edge"] > 0.02
                or abs(f["mean"] - b["mean"]) > 40
            )
            cv_sure = d_struct > 14 or (
                d_struct < 4 and abs(f["mean"] - b["mean"]) < 25
            )
        elif d is not None:
            cv_occ = d >= 0.45 or (d >= 0.2 and f["edge"] >= 0.03 and f["std"] >= 22)
            cv_sure = d >= 0.6 or d <= 0.08
        elif f is not None:
            cv_occ = f["std"] > thr_std or f["edge"] > thr_edge
            cv_sure = (f["std"] > 2 * thr_std and f["edge"] > 2 * thr_edge) or (
                f["std"] < 0.6 * thr_std and f["edge"] < 0.3 * thr_edge
            )
        veh, occ, sure = None, False, True
        if vehicles is not None:
            if hit is not None:
                veh, occ = hit, True  # YOLO vio un vehiculo
            elif wh is not None and cv_occ:
                veh, occ = wh, True  # deteccion debil + OpenCV de acuerdo
            elif wh is not None:
                sure = False
            elif (
                SETTINGS.get("opencv_rescue", False)
                and cv_occ
                and cv_sure
                and d is not None
                and d >= 0.6
            ):
                occ = True
        else:  # sin YOLO: solo OpenCV
            occ, sure = cv_occ, cv_sure
            if not occ and d is not None and d <= 0.05:
                learn_ids.append(sid)
        if not occ:
            raw[sid] = {
                "occupied": False,
                "type": None,
                "color": None,
                "sure": sure,
                "score": d,
            }
            continue
        if veh is not None:
            x1, y1, x2, y2 = [int(v) for v in veh["box"]]
            bw, bh = x2 - x1, y2 - y1
            reg = hsv[
                max(0, y1 + bh // 4) : max(1, y2 - bh // 4),
                max(0, x1 + bw // 4) : max(1, x2 - bw // 4),
            ]
            med = (
                np.median(reg.reshape(-1, 3), axis=0)
                if reg.size
                else (f["hsv"] if f else (0, 0, 128))
            )
            raw[sid] = {
                "occupied": True,
                "type": veh["type"],
                "color": _color_name(*med),
                "sure": sure,
                "score": d,
            }
        else:
            hv = f["hsv"] if f is not None else (0, 0, 128)
            raw[sid] = {
                "occupied": True,
                "type": "vehiculo",
                "color": _color_name(*hv),
                "sure": sure,
                "score": d,
            }
    if learn_ids:
        BASELINE.learn(feats, learn_ids)
    return raw, ("yolo" if vehicles is not None else "opencv")


def analyze_raw(frame, spaces, config):
    """Analiza los espacios usando el motor local."""
    raw, mode = local_analyze(frame, spaces, config)
    if mode == "yolo":
        return raw, f"[YOLO + OpenCV ({YOLO['name']})]", mode
    return (
        raw,
        f"[SOLO OpenCV, YOLO no disponible: {YOLO['why'] or 'desactivado'}. Menos preciso.]",
        mode,
    )
class OccupancySmoother:
    """Evita parpadeo: cambiar de estado exige N analisis seguidos iguales."""

    def __init__(self, confirm: int = 2):
        self.confirm = max(1, confirm)
        self.state: dict = {}
        self.pending: dict = {}

    def has_pending(self) -> bool:
        return any(v > 0 for v in self.pending.values())

    def update(self, raw: dict, spaces: list) -> dict:
        for sp in spaces:
            sid = sp["id"]
            r = raw.get(sid)
            if r is None:  # el modelo no dijo nada: conservar
                self.state.setdefault(sid, None)
                continue
            cur = self.state.get(sid, "new")
            new_val = (
                {"type": r["type"], "color": r["color"]} if r["occupied"] else None
            )
            if cur == "new":
                self.state[sid] = new_val
                self.pending[sid] = 0
            elif (cur is not None) == r["occupied"]:
                self.pending[sid] = 0
                if new_val:
                    self.state[sid] = new_val
            else:
                self.pending[sid] = self.pending.get(sid, 0) + 1
                if self.pending[sid] >= self.confirm:
                    self.state[sid] = new_val
                    self.pending[sid] = 0
        return {sp["id"]: self.state.get(sp["id"]) for sp in spaces}


def draw_state(
    frame: np.ndarray, spaces: list, config: dict, occupied: dict
) -> np.ndarray:
    """Dibuja verde/rojo sobre CUALQUIER frame segun el ultimo estado conocido."""
    h, w = frame.shape[:2]
    annotated = frame.copy()
    fs = max(0.6, w / 1800)
    for sp in spaces:
        sid = sp["id"]
        pts = _scaled_points(sp, w, h, config)
        det = occupied.get(sid)
        col = (0, 0, 220) if det else (0, 210, 0)
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [pts], col)
        cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)
        cv2.polylines(annotated, [pts], True, col, max(2, w // 500))
        tx, ty = int(pts[:, 0].min()) + 6, max(25, int(pts[:, 1].min()) + 24)
        _put_label(
            annotated,
            f"{sid} {'OCUPADO' if det else 'LIBRE'}",
            (tx, ty),
            fs,
            (255, 255, 255),
            col,
        )
        if det:
            _put_label(
                annotated,
                f"{det['type']} - {det['color']}",
                (tx, ty + int(28 * fs) + 8),
                fs * 0.85,
                (0, 0, 0),
                (80, 200, 255),
                1,
            )
    return annotated


def draw_camera_status(
    frame: np.ndarray, spaces: list, config: dict, occupied
) -> np.ndarray:
    output = (
        draw_state(frame, spaces, config, occupied)
        if occupied is not None
        else frame.copy()
    )
    count = (
        str(sum(value is not None for value in occupied.values()))
        if occupied is not None
        else "--"
    )
    stamp = time.strftime("%d/%m/%Y %H:%M:%S")
    _put_label(
        output,
        f"{stamp}  |  OCUPADOS: {count}/{len(spaces)}",
        (10, max(24, int(output.shape[1] / 40))),
        max(0.55, output.shape[1] / 1800),
        (255, 255, 255),
        (0, 0, 0),
        1,
    )
    return output


def build_result(frame, spaces, config, occupied, notes="", mode="yolo") -> dict:
    n = sum(v is not None for v in occupied.values())
    return {
        "occupied": occupied,
        "occupied_count": n,
        "available_count": len(occupied) - n,
        "image": draw_state(frame, spaces, config, occupied),
        "notes": notes,
        "mode": mode,
        "timestamp": time.strftime("%d/%m/%Y %H:%M:%S"),
    }


def analyze_frame(frame: np.ndarray, spaces: list, config: dict) -> dict:
    """Analisis local de UNA imagen con YOLO y OpenCV."""
    raw, notes, mode = analyze_raw(frame, spaces, config)
    occupied = {
        sp["id"]: (
            {"type": raw[sp["id"]]["type"], "color": raw[sp["id"]]["color"]}
            if sp["id"] in raw and raw[sp["id"]]["occupied"]
            else None
        )
        for sp in spaces
    }
    missing = [sp["id"] for sp in spaces if sp["id"] not in raw]
    if missing:
        shown = ", ".join(missing[:10]) + (
            f" y {len(missing) - 10} mas" if len(missing) > 10 else ""
        )
        notes = (notes + f" [Sin respuesta para: {shown}]").strip()
    return build_result(frame, spaces, config, occupied, notes, mode)


class AsyncAnalyzer:
    """Analiza capturas en un hilo aparte sin congelar la vista en vivo."""

    def __init__(
        self,
        spaces,
        config,
        on_result,
        on_error,
        interval_s=None,
        confirm_frames=None,
    ):
        self.spaces, self.config = spaces, config
        self.on_result, self.on_error = on_result, on_error
        self.interval_s = (
            SETTINGS["analysis_interval_s"] if interval_s is None else interval_s
        )
        confirm = (
            SETTINGS["confirm_frames"] if confirm_frames is None else confirm_frames
        )
        self.smoother = OccupancySmoother(confirm)
        self.occupied = None
        self._busy = False
        self._latest = None
        self._sig = None
        self._last_submit = 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._ev = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _signature(frame):
        return cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (64, 64),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)

    def offer(self, frame, force=False):
        now = time.time()
        if self._busy or now - self._last_submit < self.interval_s:
            return False
        sig = self._signature(frame)
        if (
            not force
            and self.occupied is not None
            and self._sig is not None
            and not self.smoother.has_pending()  # cambio por confirmar: analizar de nuevo
            and now - self._last_submit < SETTINGS["force_refresh_s"]
            and float(np.abs(sig - self._sig).mean()) < SETTINGS["change_threshold"]
        ):
            return False  # escena igual: no gastar cuota
        self._busy = True
        self._last_submit, self._sig = now, sig
        with self._lock:
            self._latest = frame.copy()
        self._ev.set()
        return True

    def _run(self):
        while True:
            self._ev.wait()
            self._ev.clear()
            if self._stop:
                return
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is None:
                continue
            try:
                raw, notes, mode = analyze_raw(frame, self.spaces, self.config)
                self.occupied = self.smoother.update(raw, self.spaces)
                self.on_result(
                    build_result(
                        frame, self.spaces, self.config, self.occupied, notes, mode
                    )
                )
            except Exception as e:
                self.on_error(str(e))
            finally:
                self._busy = False

    def stop(self):
        self._stop = True
        self._ev.set()


# ──────────────────────────────────────────────
#  DETECCION AUTOMATICA DE ESPACIOS (lineas de pintura)
# ──────────────────────────────────────────────
def _detect_with_orientation(segs, phi, W, H, maskd, prefer="dense"):
    """segs: array Nx5 (x1,y1,x2,y2,len). phi: direccion de las lineas divisorias.
    Devuelve lista de filas; cada fila = lista de (u0,u1,va,vb) en el marco (u,v)."""
    big = max(W, H)
    eu = np.array([np.cos(phi), np.sin(phi)])
    ev = np.array([-np.sin(phi), np.cos(phi)])
    chosen = []
    for x1, y1, x2, y2, L in segs:
        ang = np.arctan2(y2 - y1, x2 - x1)
        d = abs((ang - phi + np.pi / 2) % np.pi - np.pi / 2)
        if d < np.radians(12):
            p1, p2 = np.array([x1, y1]), np.array([x2, y2])
            u1_, u2_ = p1 @ eu, p2 @ eu
            v_ = (p1 @ ev + p2 @ ev) / 2
            chosen.append((v_, min(u1_, u2_), max(u1_, u2_), L))
    if len(chosen) < 3:
        return []
    chosen.sort()
    # 1) agrupar por v (misma linea)  2) separar por huecos en u
    tol_v, gap_u = 0.012 * big, 0.05 * big
    dividers, group = [], [chosen[0]]

    def flush(g):
        g = sorted(g, key=lambda s: s[1])
        cur = [g[0]]
        for s in g[1:]:
            if s[1] - max(c[2] for c in cur) <= gap_u:
                cur.append(s)
            else:
                dividers.append(cur)
                cur = [s]
        dividers.append(cur)

    for s in chosen[1:]:
        if s[0] - np.mean([c[0] for c in group]) <= tol_v:
            group.append(s)
        else:
            flush(group)
            group = [s]
    flush(group)
    divs = []
    for d in dividers:
        wsum = sum(c[3] for c in d)
        v = sum(c[0] * c[3] for c in d) / wsum
        u0, u1 = min(c[1] for c in d), max(c[2] for c in d)
        if u1 - u0 < 0.07 * big:
            continue
        # una linea de pintura real esta presente a lo largo de casi toda su longitud
        ts = np.linspace(u0, u1, 40)
        xs = np.clip((ts * eu[0] + v * ev[0]).astype(int), 0, W - 1)
        ys = np.clip((ts * eu[1] + v * ev[1]).astype(int), 0, H - 1)
        if (maskd[ys, xs] > 0).mean() >= 0.7:
            divs.append([v, u0, u1])
    # filas: dividers cuyos rangos en u se solapan
    divs.sort(key=lambda d: (d[1] + d[2]) / 2)
    rows = []
    for d in divs:
        for r in rows:
            r0 = np.median([x[1] for x in r])
            r1 = np.median([x[2] for x in r])
            ov = min(d[2], r1) - max(d[1], r0)
            if ov / max(1e-6, min(d[2] - d[1], r1 - r0)) > 0.55:
                r.append(d)
                break
        else:
            rows.append([d])
    out = []
    for r in rows:
        r.sort(key=lambda d: d[0])
        u0 = float(np.median([d[1] for d in r]))
        u1 = float(np.median([d[2] for d in r]))
        remaining = list(r)
        while len(remaining) >= 3:
            vs = [d[0] for d in remaining]
            cands = {
                round(b - a) for a, b in zip(vs[:-1], vs[1:]) if b - a >= 0.04 * big
            }
            allc, best = [], None
            for g in cands:
                for i in range(len(vs)):
                    chain, cur = [i], vs[i]
                    while True:
                        nxt = None
                        for step in (1, 2):  # permite 1 divisor perdido
                            tgt = cur + g * step
                            near = [
                                j
                                for j in range(chain[-1] + 1, len(vs))
                                if abs(vs[j] - tgt) < 0.18 * g
                            ]
                            if near:
                                nxt = (min(near, key=lambda j: abs(vs[j] - tgt)), step)
                                break
                        if nxt is None:
                            break
                        chain.append(nxt[0])
                        cur = vs[nxt[0]]
                    allc.append((g, chain))
            allc = [c for c in allc if len(c[1]) >= 3]
            if not allc:
                break
            maxlen = max(len(c[1]) for c in allc)
            if prefer == "coarse":
                # espaciado mas grande que aun forme una fila razonable
                pool = [c for c in allc if len(c[1]) >= max(3, 0.4 * maxlen)]
                best = max(pool, key=lambda c: (c[0], len(c[1])))
            else:
                best = max(allc, key=lambda c: len(c[1]))
            g, chain = best
            u0 = float(np.median([remaining[j][1] for j in chain]))
            u1 = float(np.median([remaining[j][2] for j in chain]))
            row_spaces = []
            for a, b in zip(chain[:-1], chain[1:]):
                n = int(round((vs[b] - vs[a]) / g))
                step = (vs[b] - vs[a]) / n
                row_spaces += [
                    (u0, u1, vs[a] + k * step, vs[a] + (k + 1) * step) for k in range(n)
                ]
            out.append(row_spaces)
            remaining = [d for j, d in enumerate(remaining) if j not in set(chain)]
    return out, eu, ev


def detect_parking_spaces(img: np.ndarray, variant: int = 0) -> list:
    """Busca las lineas de pintura y devuelve [{'id','points'}] en coordenadas de img.
    Funciona bien con vista aerea/cenital y lineas visibles. Lista vacia si no encuentra.
    """
    h, w = img.shape[:2]
    s = 1000.0 / max(h, w) if max(h, w) > 1000 else 1.0
    small = (
        cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        if s != 1
        else img
    )
    H, W = small.shape[:2]
    big = max(H, W)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    k = int(max(15, big * 0.03)) | 1
    tophat = cv2.morphologyEx(
        gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    thr, _ = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((tophat > max(25, thr)) & (gray > 140)).astype(np.uint8) * 255
    maskd = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    lines = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 180,
        threshold=40,
        minLineLength=int(0.06 * big),
        maxLineGap=int(0.02 * big),
    )
    if lines is None or len(lines) < 4:
        return []
    segs = np.array(
        [
            [x1, y1, x2, y2, np.hypot(x2 - x1, y2 - y1)]
            for x1, y1, x2, y2 in lines[:, 0]
        ],
        np.float64,
    )
    ang = np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0]) % np.pi
    hist, edges = np.histogram(ang, bins=90, range=(0, np.pi), weights=segs[:, 4])
    hist = np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5) / 5, "same")[2:-2]
    peak = edges[int(np.argmax(hist))] + np.pi / 180
    dd = (ang - peak + np.pi / 2) % np.pi - np.pi / 2
    sel = np.abs(dd) < np.radians(5)
    phi1 = (
        float(peak + np.average(dd[sel], weights=segs[sel, 4]))
        if sel.any()
        else float(peak)
    )
    best = None
    for phi in (phi1, phi1 + np.pi / 2):
        res = _detect_with_orientation(
            segs, phi, W, H, maskd, "dense" if variant == 0 else "coarse"
        )
        if not res:
            continue
        rows, eu, ev = res
        n = sum(len(r) for r in rows)
        if best is None or n > best[0]:
            best = (n, rows, eu, ev)
    if best is None:
        return []
    _, rows, eu, ev = best
    polys = []
    for row in rows:
        row_polys = []
        for u0, u1, va, vb in row:
            pts = [u * eu + v * ev for u, v in ((u0, va), (u1, va), (u1, vb), (u0, vb))]
            pts = np.clip(np.array(pts) / s, 0, [w - 1, h - 1])
            row_polys.append(pts)
        polys.append(row_polys)
    polys.sort(key=lambda r: np.mean([p[:, 1].mean() for p in r]))
    uniq = []
    for row in polys:
        keep = []
        for p in row:
            c = p.mean(axis=0)
            size = np.linalg.norm(p[0] - p[2])
            if all(
                np.linalg.norm(c - q.mean(axis=0)) > 0.3 * size
                for r2 in uniq
                for q in r2
            ) and all(np.linalg.norm(c - q.mean(axis=0)) > 0.3 * size for q in keep):
                keep.append(p)
        if keep:
            uniq.append(keep)
    polys = uniq
    spaces, n = [], 0
    for row in polys:
        row.sort(key=lambda p: p[:, 0].mean())
        for p in row:
            n += 1
            # orden de esquinas: arriba-izq, arriba-der, abajo-der, abajo-izq
            c = p.mean(axis=0)
            order = sorted(
                range(4), key=lambda i: np.arctan2(p[i, 1] - c[1], p[i, 0] - c[0])
            )
            p = p[order]
            start = int(np.argmin(p[:, 0] + p[:, 1]))
            p = np.roll(p, -start, axis=0)
            spaces.append({"id": f"A{n}", "points": [[int(x), int(y)] for x, y in p]})
    return spaces


# ──────────────────────────────────────────────
#  APLICACION TKINTER
# ──────────────────────────────────────────────
