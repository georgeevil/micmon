#!/usr/bin/env python3
"""micmon: indicative noise monitor for the ECM999U on micnode-01.

Follows the metrics of Costa Rica Decreto Ejecutivo 44486-S "Reglamento para el
control del ruido ambiental" (Ministerio de Salud, 2024):
  * LAeq over continuous 15-minute intervals (Art. 34 b) and per day/night
    period (Art. 21; periods per Art. 4 defs 28-29)
  * L90 as the ambient level (Art. 4 def 20, Art. 33)
  * Fast / Slow time weighting and Peak (Art. 33, 36)
  * Table 1 limits per receiving zone, Art. 16 adjustments
  * 1/3-octave and octave band levels (Art. 4 def 2, Art. 14 d)

This is NOT a Class 1/2 IEC 61672-1 sound level meter (Art. 12, 14) and its
readings have no legal validity (Art. 20). Everything is computed in dBFS;
dB SPL needs a calibration offset (Art. 32.3), stored in config.json.
"""
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zoneinfo import ZoneInfo

import numpy as np
from scipy import signal

DEVICE = os.environ.get("MICMON_DEVICE", "plughw:CARD=ECM999U")
CARD = os.environ.get("MICMON_CARD", "ECM999U")
PORT = int(os.environ.get("MICMON_PORT", "8080"))
# Read-only view for the public tunnel: no settings, slower stream, viewer cap.
# Bound to localhost; cloudflared on this host is the only client.
PUBLIC_PORT = int(os.environ.get("MICMON_PUBLIC_PORT", "8081"))
PUBLIC_EVERY = 5          # public stream sends every 5th frame (2/s)
PUBLIC_MAX_STREAMS = 40
TZ = ZoneInfo("America/Costa_Rica")
RATE = 48000
BLOCK = 4800            # 100 ms per block: live update rate and L90 sampling
N = 16384               # FFT window for band levels (2.93 Hz bins)
INTERVAL_S = 15 * 60    # Art. 34 b
STABILIZE_S = 60        # Art. 34 d
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
INTERVALS_PATH = os.path.join(HERE, "intervals.jsonl")
MEASUREMENTS_PATH = os.path.join(HERE, "measurements.jsonl")
PERIOD_PATH = os.path.join(HERE, "period.json")
# Per-unit frequency-response file (freq Hz, magnitude dB, phase deg), e.g. the
# ECM999U-0_.TXT that ships with the mic. Optional; absent -> no correction.
MIC_CAL_PATH = os.environ.get("MICMON_MIC_CAL", os.path.join(HERE, "mic-cal.txt"))
MIC_CAL_TAPS = 8193     # linear-phase FIR, ~6 Hz resolution (matches the file), 85 ms delay

# Table 1: Limites maximos permisibles en Leq dB(A) -> (diurno, nocturno)
LIMITS = {
    "residencial": (65, 40),
    "comercial": (70, 55),
    "industrial": (70, 60),
    "tranquilidad": (50, 40),
    "mixta": (70, 40),
}
# Art. 16 b, c
PENALTIES = {"impacto": 5, "intermitente": 3}

THIRDS = [25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
          630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300,
          8000, 10000, 12500, 16000, 20000]
OCTAVES = THIRDS[1::3]  # 31.5 .. 16k; each octave = 3 consecutive thirds
I1K = THIRDS.index(1000)
NB = len(THIRDS)
FLOOR = -200.0


def db(ms):
    return float(10 * np.log10(max(float(ms), 1e-20)))


# ---------------------------------------------------------------- weighting

def a_weight_db(f):
    f = np.asarray(f, dtype=float)
    f2 = f * f
    ra = (12194.0 ** 2 * f2 * f2) / (
        (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2))
        * (f2 + 12194.0 ** 2))
    with np.errstate(divide="ignore"):
        return 20 * np.log10(ra) + 2.0


def weighting_sos(kind):
    """IEC 61672 A or C weighting as a digital filter (bilinear transform)."""
    # pre-warp so the 12.2 kHz poles land where the analog ones are
    w = lambda f: 2 * RATE * np.tan(np.pi * f / RATE)
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    if kind == "A":
        z = [0.0] * 4
        p = [-w(f1)] * 2 + [-w(f2), -w(f3)] + [-w(f4)] * 2
    else:
        z = [0.0] * 2
        p = [-w(f1)] * 2 + [-w(f4)] * 2
    zd, pd, kd = signal.bilinear_zpk(z, p, 1.0, RATE)
    sos = signal.zpk2sos(zd, pd, kd)
    _, h = signal.sosfreqz(sos, worN=[1000.0], fs=RATE)
    sos[0, :3] /= abs(h[0])   # 0 dB at 1 kHz
    return sos


SOS_A = weighting_sos("A")
SOS_C = weighting_sos("C")
ALPHA_F = 1 - math.exp(-1 / (0.125 * RATE))   # Fast, 125 ms
ALPHA_S = 1 - math.exp(-1 / (1.0 * RATE))     # Slow, 1 s

def load_mic_cal(path):
    """FIR that undoes the mic's response, normalised to 0 dB at 1 kHz.

    The file lists the mic's own response (REW convention), so the correction
    is its inverse. Normalising at 1 kHz keeps a 94 dB / 1 kHz calibrator
    offset valid. Returns (fir, info) or (None, None) without a file.
    """
    try:
        rows = [ln.split() for ln in open(path) if ln.strip()]
    except FileNotFoundError:
        return None, None
    d = np.array([[float(v) for v in r[:2]] for r in rows
                  if len(r) >= 2 and r[0][0] in "0123456789."])
    f, mag = d[:, 0], d[:, 1]
    mag = mag - np.interp(1000.0, f, mag)
    grid = np.linspace(0, RATE / 2, 16385)
    corr_db = -np.interp(grid, f, mag)          # holds end values outside the file's range
    fir = signal.firwin2(MIC_CAL_TAPS, grid, 10 ** (corr_db / 20), fs=RATE)
    info = {"file": os.path.basename(path), "points": len(f),
            "range_hz": [round(float(f[0]), 1), round(float(f[-1]), 1)],
            "max_correction_db": round(float(np.abs(corr_db[(grid >= 20) & (grid <= 20000)]).max()), 2)}
    return fir, info


MIC_FIR, MIC_CAL_INFO = load_mic_cal(MIC_CAL_PATH)

WINDOW = np.hanning(N)
PSCALE = 2.0 / (N * np.sum(WINDOW ** 2))      # |X|^2 -> mean square
FREQS = np.fft.rfftfreq(N, 1 / RATE)
A_LIN = np.nan_to_num(10 ** (a_weight_db(FREQS) / 10))


def band_matrix():
    m = np.zeros((NB, len(FREQS)))
    for i, fc in enumerate(THIRDS):
        lo, hi = fc / 2 ** (1 / 6), fc * 2 ** (1 / 6)
        sel = (FREQS >= lo) & (FREQS < hi)
        if not sel.any():
            sel = FREQS == FREQS[np.argmin(abs(FREQS - fc))]
        m[i, sel] = 1.0
    return m


BANDS_Z = band_matrix()
BANDS_A = BANDS_Z * A_LIN


# ---------------------------------------------------------------- time

def now_cr():
    return datetime.now(TZ)


def period_of(t):
    """Art. 4 defs 28-29: diurno 06:00-19:59, nocturno 20:00-05:59."""
    if 6 <= t.hour < 20:
        return "diurno", t.strftime("%Y-%m-%d") + "-diurno"
    start = t if t.hour >= 20 else t - timedelta(days=1)
    return "nocturno", start.strftime("%Y-%m-%d") + "-nocturno"


def interval_start(t):
    return t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)


# ---------------------------------------------------------------- config

DEFAULT_CONFIG = {
    "zone": "residencial",
    "penalties": {"impacto": False, "intermitente": False},
    "gain": 20,
    "cal_offset_db": None,   # dB SPL = dBFS + cal_offset_db
    "cal_gain": None,
    "cal_method": None,
    "cal_ref_db": None,
    "cal_time": None,
}


def check_offset(v):
    """dB SPL = dBFS + offset. For a USB measurement mic this is roughly
    80-130 dB depending on gain; anything far outside is a typo or a
    calibration done with the calibrator off."""
    if not math.isfinite(v) or not 40 <= v <= 160:
        raise ValueError(f"offset {v} dB is implausible (expected 40-160 dB); "
                         "check the reference level and that the calibrator is on")
    return v


def load_config():
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        with open(CONFIG_PATH) as f:
            cfg.update(json.load(f))
    except FileNotFoundError:
        pass
    try:
        if cfg["cal_offset_db"] is not None:
            check_offset(float(cfg["cal_offset_db"]))
    except ValueError as e:
        print("discarding saved calibration:", e, file=sys.stderr, flush=True)
        cfg.update({k: None for k in DEFAULT_CONFIG if k.startswith("cal_")})
    return cfg


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path, limit):
    try:
        with open(path) as f:
            lines = f.readlines()[-limit:]
    except FileNotFoundError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- stats

class Stats:
    """Accumulates the Art. 33 descriptors over one measurement window."""

    def __init__(self, start):
        self.start = start
        self.ea = self.ez = 0.0      # sum of squared A / Z samples
        self.n = 0
        self.laf = []                # LAF sampled every 100 ms (for Ln)
        self.lafmax = self.lasmax = self.lcpeak = FLOOR
        self.lafmin = 1e9
        self.bea = np.zeros(NB)
        self.bez = np.zeros(NB)
        self.bframes = []            # per-frame A band levels (for band L90)

    def add(self, blk, bands_a, bands_z):
        self.ea += blk["ea"]
        self.ez += blk["ez"]
        self.n += BLOCK
        self.laf.append(blk["laf"])
        self.lafmax = max(self.lafmax, blk["lafmax"])
        self.lafmin = min(self.lafmin, blk["lafmin"])
        self.lasmax = max(self.lasmax, blk["lasmax"])
        self.lcpeak = max(self.lcpeak, blk["lcpeak"])
        self.bea += bands_a
        self.bez += bands_z
        self.bframes.append(10 * np.log10(np.maximum(bands_a, 1e-20)))

    def seconds(self):
        return self.n / RATE

    def summary(self):
        if not self.n:
            return None
        laf = np.array(self.laf)
        bf = np.array(self.bframes)
        k = len(self.bframes)
        b_a = 10 * np.log10(np.maximum(self.bea / k, 1e-20))
        b_z = 10 * np.log10(np.maximum(self.bez / k, 1e-20))
        b_l90 = np.percentile(bf, 10, axis=0)
        r = lambda v: round(float(v), 1)
        return {
            "start": self.start.isoformat(timespec="seconds"),
            "seconds": round(self.seconds(), 1),
            "laeq": r(db(self.ea / self.n)),
            "lzeq": r(db(self.ez / self.n)),
            "l10": r(np.percentile(laf, 90)),
            "l50": r(np.percentile(laf, 50)),
            "l90": r(np.percentile(laf, 10)),
            "lafmax": r(self.lafmax),
            "lafmin": r(self.lafmin),
            "lasmax": r(self.lasmax),
            "lcpeak": r(self.lcpeak),
            "bands_laeq": [r(v) for v in b_a],
            "bands_lzeq": [r(v) for v in b_z],
            "bands_l90": [r(v) for v in b_l90],
        }


class PeriodAccumulator:
    """Running LAeq and L90 for the current day/night period (Art. 21), persisted.

    L90 comes from a 0.1 dB histogram of the 100 ms LAF samples, so the
    ambient level (Art. 16 a) covers the same span as the period LAeq.
    """
    HMIN, NBINS = -160.0, 1600     # -160 .. 0 dBFS in 0.1 dB bins

    def __init__(self):
        self._reset(None, None)
        try:
            with open(PERIOD_PATH) as f:
                d = json.load(f)
            self.key, self.name, self.ea, self.n = d["key"], d["name"], d["ea"], d["n"]
            if len(d.get("hist", ())) == self.NBINS:
                self.hist = np.array(d["hist"], dtype=np.int64)
        except (FileNotFoundError, KeyError, ValueError):
            pass

    def _reset(self, key, name):
        self.key, self.name, self.ea, self.n = key, name, 0.0, 0
        self.hist = np.zeros(self.NBINS, dtype=np.int64)

    def add(self, t, ea, laf):
        name, key = period_of(t)
        if key != self.key:
            self._reset(key, name)
        self.ea += ea
        self.n += BLOCK
        i = int((laf - self.HMIN) * 10)
        self.hist[min(max(i, 0), self.NBINS - 1)] += 1

    def save(self):
        save_json(PERIOD_PATH, {"key": self.key, "name": self.name,
                                "ea": self.ea, "n": self.n,
                                "hist": self.hist.tolist()})

    def l90(self):
        total = int(self.hist.sum())
        if not total:
            return None
        i = int(np.searchsorted(np.cumsum(self.hist), 0.10 * total))
        return round(self.HMIN + (i + 0.5) / 10, 1)

    def summary(self):
        if not self.n:
            return None
        return {"key": self.key, "name": self.name,
                "seconds": round(self.n / RATE),
                "laeq": round(db(self.ea / self.n), 1),
                "l90": self.l90(),
                "l90_seconds": round(int(self.hist.sum()) * BLOCK / RATE)}


# ---------------------------------------------------------------- analyzer

class Analyzer:
    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.cfg = load_config()
        self.frame = None
        self.seq = 0
        self.error = None
        self.gain_now = None
        self.interval = None
        self.period = PeriodAccumulator()
        self.measurement = None     # Art. 34 manual measurement
        self.collectors = []        # calibration captures
        self.history_rev = 0
        self.zi_a = signal.sosfilt_zi(SOS_A) * 0
        self.zi_c = signal.sosfilt_zi(SOS_C) * 0
        self.f_state = self.s_state = None
        self.ring = np.zeros(N)
        self.fir_tail = np.zeros(MIC_CAL_TAPS - 1)
        self.last_save = 0.0
        self.set_gain(self.cfg["gain"])

    # -- gain: pinned by micmon so a calibration stays valid
    def set_gain(self, g):
        try:
            subprocess.run(["amixer", "-q", "-c", CARD, "sset", "Mic", str(int(g))],
                           capture_output=True, timeout=5)
        except (OSError, subprocess.SubprocessError) as e:
            print("set_gain failed:", e, file=sys.stderr, flush=True)

    def poll_gain(self):
        while True:
            try:
                out = subprocess.run(["amixer", "-c", CARD, "sget", "Mic"],
                                     capture_output=True, text=True,
                                     timeout=5).stdout
                for line in out.splitlines():
                    if "Capture" in line and "[" in line:
                        self.gain_now = int(line.split("Capture")[1].split()[0])
            except Exception:
                pass
            time.sleep(3)

    def calibrated(self):
        c = self.cfg
        return (c["cal_offset_db"] is not None and c["cal_gain"] is not None
                and self.gain_now == c["cal_gain"])

    # -- capture loop
    def run(self):
        while True:
            try:
                self._capture()
            except Exception as e:
                self.error = str(e)
                print("capture error:", e, file=sys.stderr, flush=True)
            with self.cond:
                self.frame = {"error": self.error or "capture stopped"}
                self.seq += 1
                self.cond.notify_all()
            time.sleep(2)

    def _capture(self):
        cmd = ["arecord", "-q", "-D", DEVICE, "-f", "S32_LE", "-c", "1",
               "-r", str(RATE), "-t", "raw"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        try:
            while True:
                raw = proc.stdout.read(BLOCK * 4)
                if len(raw) < BLOCK * 4:
                    err = proc.stderr.read().decode(errors="replace").strip()
                    raise RuntimeError(err or "arecord exited")
                x = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2 ** 31
                self.error = None
                self._process(x)
        finally:
            proc.kill()
            proc.wait()

    def _correct(self, x):
        """Mic response correction by FFT overlap-add, keeping state across blocks."""
        if MIC_FIR is None:
            return x
        y = signal.fftconvolve(x, MIC_FIR)
        y[:len(self.fir_tail)] += self.fir_tail
        self.fir_tail = y[len(x):].copy()
        return y[:len(x)]

    def _process(self, x):
        x = self._correct(x)
        t = now_cr()
        a, self.zi_a = signal.sosfilt(SOS_A, x, zi=self.zi_a)
        c, self.zi_c = signal.sosfilt(SOS_C, x, zi=self.zi_c)
        a2 = a * a
        if self.f_state is None:
            self.f_state = self.s_state = float(a2.mean())
        f, zf = signal.lfilter([ALPHA_F], [1, ALPHA_F - 1], a2,
                               zi=[self.f_state * (1 - ALPHA_F)])
        s, zs = signal.lfilter([ALPHA_S], [1, ALPHA_S - 1], a2,
                               zi=[self.s_state * (1 - ALPHA_S)])
        self.f_state, self.s_state = float(f[-1]), float(s[-1])
        blk = {
            "ea": float(a2.sum()),
            "ez": float((x * x).sum()),
            "laf": db(f[-1]),
            "lafmax": db(f.max()),
            "lafmin": db(f.min()),
            "las": db(s[-1]),
            "lasmax": db(s.max()),
            "lcpeak": float(20 * np.log10(max(np.abs(c).max(), 1e-10))),
            "zpeak": float(np.abs(x).max()),   # raw sample peak, for clipping checks
        }

        self.ring = np.concatenate((self.ring[BLOCK:], x))
        spec = np.fft.rfft(self.ring * WINDOW)
        pw = (spec.real ** 2 + spec.imag ** 2) * PSCALE
        bands_a = BANDS_A @ pw
        bands_z = BANDS_Z @ pw
        blk["z1k"] = float(bands_z[I1K])

        with self.lock:
            self._accumulate(t, blk, bands_a, bands_z)
            frame = {
                "t": t.isoformat(timespec="milliseconds"),
                "laf": round(blk["laf"], 1),
                "las": round(blk["las"], 1),
                "lcpeak": round(blk["lcpeak"], 1),
                "leq100": round(db(blk["ea"] / BLOCK), 1),
                "bands_a": [round(db(v), 1) for v in bands_a],
                "bands_z": [round(db(v), 1) for v in bands_z],
            }
            if self.seq % 10 == 0:
                frame["summary"] = self._summary_locked()
            self.frame = frame
            self.seq += 1
            self.cond.notify_all()

    def _accumulate(self, t, blk, bands_a, bands_z):
        # 15-minute clock-aligned intervals (Art. 34 b)
        start = interval_start(t)
        if self.interval is None or self.interval.start != start:
            if self.interval is not None:
                self._close_interval()
            self.interval = Stats(start)
        self.interval.add(blk, bands_a, bands_z)
        self.period.add(t, blk["ea"], blk["laf"])

        m = self.measurement
        if m and m["state"] in ("estabilizacion", "medicion"):
            el = (t - m["t0"]).total_seconds()
            if m["state"] == "estabilizacion" and el >= STABILIZE_S:
                m["state"] = "medicion"
                m["stats"] = Stats(t)
            if m["state"] == "medicion":
                m["stats"].add(blk, bands_a, bands_z)
                if m["stats"].seconds() >= INTERVAL_S:
                    m["state"] = "completa"
                    m["result"] = self._record(m["stats"], m["stats"].start)
                    m["result"]["kind"] = "medicion_art34"
                    append_jsonl(MEASUREMENTS_PATH, m["result"])
                    self.history_rev += 1

        for col in self.collectors:
            if len(col["blocks"]) < col["need"]:
                col["blocks"].append(blk)
                if len(col["blocks"]) == col["need"]:
                    col["done"].set()

        if time.time() - self.last_save > 60:
            self.period.save()
            self.last_save = time.time()

    def _record(self, stats, start):
        """Summary plus the context needed to judge it later."""
        s = stats.summary()
        pname, pkey = period_of(start)
        s.update({
            "period": pname,
            "zone": self.cfg["zone"],
            "limit": LIMITS[self.cfg["zone"]][0 if pname == "diurno" else 1],
            "penalties": dict(self.cfg["penalties"]),
            "cal_offset_db": self.cfg["cal_offset_db"] if self.calibrated() else None,
            "gain": self.gain_now,
        })
        return s

    def _close_interval(self):
        iv = self.interval
        if iv.seconds() >= 60:
            rec = self._record(iv, iv.start)
            rec["coverage"] = round(iv.seconds() / INTERVAL_S, 3)
            rec["kind"] = "intervalo_15min"
            rec.pop("bands_l90", None)
            append_jsonl(INTERVALS_PATH, rec)
            self.history_rev += 1
        self.period.save()

    def _summary_locked(self):
        m = self.measurement
        ms = None
        if m:
            ms = {"state": m["state"], "t0": m["t0"].isoformat(timespec="seconds"),
                  "elapsed": round((now_cr() - m["t0"]).total_seconds()),
                  "stabilize_s": STABILIZE_S, "duration_s": INTERVAL_S}
            if m["state"] == "medicion":
                ms["live"] = m["stats"].summary()
            if m.get("result"):
                ms["result"] = m["result"]
        iv = self.interval.summary() if self.interval else None
        return {
            "interval": iv,
            "interval_end": (self.interval.start + timedelta(seconds=INTERVAL_S)
                             ).isoformat(timespec="seconds") if self.interval else None,
            "period": self.period.summary(),
            "measurement": ms,
            "config": self.cfg,
            "calibrated": self.calibrated(),
            "mic_cal": MIC_CAL_INFO,
            "gain_now": self.gain_now,
            "history_rev": self.history_rev,
            "limits": LIMITS,
            "penalty_db": PENALTIES,
        }

    # -- API actions
    def update_config(self, d):
        with self.lock:
            c = self.cfg
            if d.get("zone") in LIMITS:
                c["zone"] = d["zone"]
            for k in PENALTIES:
                if k in d.get("penalties", {}):
                    c["penalties"][k] = bool(d["penalties"][k])
            if "gain" in d:
                g = int(d["gain"])
                if not 0 <= g <= 30:
                    raise ValueError("gain must be 0..30")
                c["gain"] = g
                self.set_gain(g)
            if "cal_offset_db" in d:   # manual entry or clearing
                v = d["cal_offset_db"]
                if v is not None:
                    v = check_offset(float(v))
                c["cal_offset_db"] = v
                c["cal_gain"] = None if v is None else c["gain"]
                c["cal_method"] = None if v is None else "manual"
                c["cal_ref_db"] = None
                c["cal_time"] = None if v is None else now_cr().isoformat(timespec="seconds")
            save_json(CONFIG_PATH, c)
            return c

    def calibrate(self, ref_db, method, seconds):
        """Capture `seconds` of audio and set dB SPL = dBFS + offset.

        method 'calibrador': acoustic calibrator tone -> 1 kHz third-octave level
                             (ignores background noise in other bands).
        method 'referencia': reference meter LAeq over the same seconds.
        method 'telefono':   same as 'referencia' but flagged as approximate
                             (phone SPL app, roughly +/-5 dB) on the pages.
        Refuses a clipped capture, and in calibrator mode one with no 1 kHz tone.
        """
        # skip blocks until the FFT window (and correction FIR) hold only new audio
        settle = math.ceil((N + MIC_CAL_TAPS) / BLOCK)
        col = {"need": int(seconds * 10) + settle, "blocks": [], "done": threading.Event()}
        with self.lock:
            self.collectors.append(col)
        try:
            if not col["done"].wait(seconds + settle * BLOCK / RATE + 10):
                raise RuntimeError("capture timed out")
        finally:
            with self.lock:
                self.collectors.remove(col)
        blocks = col["blocks"][settle:]
        peak = 20 * math.log10(max(max(b["zpeak"] for b in blocks), 1e-10))
        if peak > -1.0:
            raise ValueError(f"input clipped (peak {peak:.1f} dBFS): lower the mic gain "
                             f"(e.g. 10), then calibrate again")
        z1k = sum(b["z1k"] for b in blocks) / len(blocks)
        zall = sum(b["ez"] for b in blocks) / (len(blocks) * BLOCK)
        tone_share = z1k / max(zall, 1e-20)
        if method == "calibrador":
            if tone_share < 0.8:
                raise ValueError(f"no 1 kHz calibrator tone found (only {tone_share:.0%} of the "
                                 "energy is in the 1 kHz band): is the calibrator on and seated?")
            measured = db(z1k)
        else:
            measured = db(sum(b["ea"] for b in blocks) / (len(blocks) * BLOCK))
        offset = check_offset(round(ref_db - measured, 2))
        with self.lock:
            c = self.cfg
            c.update({"cal_offset_db": offset,
                      "cal_gain": self.gain_now, "cal_method": method,
                      "cal_ref_db": ref_db,
                      "cal_time": now_cr().isoformat(timespec="seconds")})
            save_json(CONFIG_PATH, c)
        return {"measured_dbfs": round(measured, 2), "offset": c["cal_offset_db"],
                "peak_dbfs": round(peak, 1), "tone_share": round(tone_share, 3)}

    def start_measurement(self):
        with self.lock:
            self.measurement = {"state": "estabilizacion", "t0": now_cr()}

    def cancel_measurement(self):
        with self.lock:
            self.measurement = None


AN = None


class Handler(BaseHTTPRequestHandler):
    public = False

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/meta":
            self._json({"thirds": THIRDS, "octaves": OCTAVES, "rate": RATE,
                        "block_s": BLOCK / RATE, "interval_s": INTERVAL_S,
                        "limits": LIMITS, "penalty_db": PENALTIES,
                        "readonly": self.public,
                        "stream_fps": RATE / BLOCK / (PUBLIC_EVERY if self.public else 1)})
        elif self.path == "/api/history":
            self._json({"intervals": read_jsonl(INTERVALS_PATH, 96 * 7),
                        "measurements": read_jsonl(MEASUREMENTS_PATH, 50)})
        elif self.path == "/stream":
            if self.public and not PUBLIC_STREAMS.acquire(blocking=False):
                self.send_error(503, "too many viewers")
                return
            try:
                self._stream(PUBLIC_EVERY if self.public else 1)
            finally:
                if self.public:
                    PUBLIC_STREAMS.release()
        else:
            self.send_error(404)

    def _stream(self, every):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        seq = 0
        try:
            with AN.lock:
                first = AN._summary_locked()
            self.wfile.write(b"data: " + json.dumps({"summary": first}).encode() + b"\n\n")
            while True:
                with AN.cond:
                    AN.cond.wait_for(lambda: AN.seq != seq, timeout=5)
                    seq, frame = AN.seq, AN.frame
                if frame is None:
                    self.wfile.write(b": keepalive\n\n")
                elif seq % every == 0 or "summary" in frame or "error" in frame:
                    self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                else:
                    continue
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if self.public:
            self.send_error(403, "read-only")
            return
        try:
            d = self._body()
            if self.path == "/api/config":
                self._json(AN.update_config(d))
            elif self.path == "/api/calibrate":
                ref = float(d["ref_db"])
                method = d.get("method", "calibrador")
                if method not in ("calibrador", "referencia", "telefono"):
                    raise ValueError("method")
                secs = min(max(float(d.get("seconds", 10)), 3), 60)
                self._json(AN.calibrate(ref, method, secs))
            elif self.path == "/api/measurement/start":
                AN.start_measurement()
                self._json({"ok": True})
            elif self.path == "/api/measurement/cancel":
                AN.cancel_measurement()
                self._json({"ok": True})
            else:
                self.send_error(404)
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            self._json({"error": str(e)}, 400)


class PublicHandler(Handler):
    public = True


PUBLIC_STREAMS = threading.BoundedSemaphore(PUBLIC_MAX_STREAMS)


def main():
    global AN
    AN = Analyzer()
    threading.Thread(target=AN.poll_gain, daemon=True).start()
    threading.Thread(target=AN.run, daemon=True).start()
    pub = ThreadingHTTPServer(("127.0.0.1", PUBLIC_PORT), PublicHandler)
    pub.daemon_threads = True
    threading.Thread(target=pub.serve_forever, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print("mic response correction:", MIC_CAL_INFO or "none (no " + MIC_CAL_PATH + ")", flush=True)
    print(f"micmon on http://0.0.0.0:{PORT}/ (admin), read-only on "
          f"127.0.0.1:{PUBLIC_PORT}  device={DEVICE}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
