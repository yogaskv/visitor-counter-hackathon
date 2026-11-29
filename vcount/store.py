"""Durable storage for visitor events, face embeddings, crops and logs."""
import json
import logging
import os
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(
    face_id INTEGER PRIMARY KEY,
    created_video_s REAL,
    created_at TEXT,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS events(
    id INTEGER PRIMARY KEY,
    face_id INTEGER,
    event TEXT,
    video_time_s REAL,
    x1 INTEGER,
    y1 INTEGER,
    x2 INTEGER,
    y2 INTEGER,
    crop TEXT,
    created_at TEXT
);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)

        self.db = sqlite3.connect(self.out / "visitors.db")
        self.db.executescript(SCHEMA)

        self.jsonl_path = self.out / "events.jsonl"
        self.log_path = self.out / "events.log"

        self._reconcile_jsonl()
        self._reconcile_log()

        self.jsonl = open(self.jsonl_path, "a", encoding="utf-8")

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False

        # Avoid duplicate handlers when Store is recreated in-process.
        for handler in list(self.log.handlers):
            self.log.removeHandler(handler)
            handler.close()

        self._handler = logging.FileHandler(
            self.log_path, encoding="utf-8"
        )
        self._handler.setFormatter(
            logging.Formatter("%(asctime)s %(message)s")
        )
        self.log.addHandler(self._handler)

    def _write_crop_atomic(self, path, crop):
        """Write, verify and atomically publish a JPEG crop."""
        if crop is None or crop.size == 0:
            raise ValueError("Cannot save an empty face crop")

        path.parent.mkdir(parents=True, exist_ok=True)

        temp = path.with_name(
            f"{path.stem}.{uuid.uuid4().hex}.tmp.jpg"
        )

        try:
            ok = cv2.imwrite(
                str(temp),
                crop,
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )

            if not ok or not temp.is_file():
                raise IOError(f"Could not write crop: {temp}")

            decoded = cv2.imread(str(temp))
            if decoded is None or decoded.size == 0:
                raise IOError(f"Crop verification failed: {temp}")

            os.replace(temp, path)

        finally:
            if temp.exists():
                temp.unlink()

    def _append_jsonl(self, event):
        """Append one complete JSONL record."""
        line = json.dumps(event, separators=(",", ":")) + "\n"

        self.jsonl.write(line)
        self.jsonl.flush()
        os.fsync(self.jsonl.fileno())

    def _reconcile_jsonl(self):
        """Discard incomplete JSONL lines and reconstruct missing records."""
        if not self.jsonl_path.exists():
            self.jsonl_path.touch()

        valid_lines = []

        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for raw in f.readlines():
                if not raw.endswith("\n"):
                    continue

                try:
                    data = json.loads(raw)
                    if all(
                        k in data
                        for k in (
                            "face_id",
                            "event",
                            "video_time_s",
                            "bbox",
                            "crop",
                        )
                    ):
                        valid_lines.append((raw, data))
                except (json.JSONDecodeError, TypeError):
                    continue

        existing = Counter(
            (
                data["face_id"],
                data["event"],
                round(float(data["video_time_s"]), 2),
                data["crop"],
            )
            for _, data in valid_lines
        )

        missing = []

        rows = self.db.execute(
            """
            SELECT face_id, event, video_time_s,
                   x1, y1, x2, y2, crop
            FROM events
            ORDER BY id
            """
        ).fetchall()

        for face_id, event, t, x1, y1, x2, y2, crop in rows:
            key = (face_id, event, round(float(t), 2), crop)

            if existing[key] > 0:
                existing[key] -= 1
                continue

            data = {
                "face_id": face_id,
                "event": event,
                "video_time_s": round(float(t), 2),
                "bbox": [x1, y1, x2, y2],
                "crop": crop,
            }
            missing.append(json.dumps(data) + "\n")

        temp = self.jsonl_path.with_name(
            self.jsonl_path.name + ".tmp"
        )

        with open(temp, "w", encoding="utf-8") as f:
            f.writelines(raw for raw, _ in valid_lines)
            f.writelines(missing)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp, self.jsonl_path)

    def _reconcile_log(self):
        """Ensure every committed event has a log line."""
        if not self.log_path.exists():
            self.log_path.touch()

        existing_text = self.log_path.read_text(
            encoding="utf-8", errors="replace"
        )

        rows = self.db.execute(
            """
            SELECT face_id, event, video_time_s,
                   x1, y1, x2, y2, crop, created_at
            FROM events
            ORDER BY id
            """
        ).fetchall()

        missing_lines = []

        for (
            face_id,
            event,
            t,
            x1,
            y1,
            x2,
            y2,
            crop,
            created_at,
        ) in rows:
            marker = f"crop={crop}"

            if marker in existing_text:
                continue

            bbox = [x1, y1, x2, y2]

            missing_lines.append(
                f"{created_at} t={t:.2f} {event} "
                f"face_id={face_id} bbox={bbox} crop={crop}\n"
            )

        if missing_lines:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.writelines(missing_lines)
                f.flush()
                os.fsync(f.fileno())

    def load_faces(self):
        rows = self.db.execute(
            "SELECT face_id, embedding FROM faces ORDER BY face_id"
        ).fetchall()

        return [
            (fid, np.frombuffer(blob, dtype=np.float32).copy())
            for fid, blob in rows
        ]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            """
            INSERT INTO faces(created_video_s, created_at, embedding)
            VALUES (?, ?, ?)
            """,
            (
                round(float(video_s), 2),
                now_iso(),
                emb.astype(np.float32).tobytes(),
            ),
        )

        self.db.commit()
        return cur.lastrowid

    def add_event(self, ev):
        """Save verified crop, database event, JSONL and log."""
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]

        if ev.event not in ("entry", "exit"):
            raise ValueError(f"Invalid event type: {ev.event}")

        folder = "entries" if ev.event == "entry" else "exits"
        date_folder = datetime.now().strftime("%Y-%m-%d")

        filename = (
            f"{ev.face_id}_{ev.event}_{t:.2f}_"
            f"{uuid.uuid4().hex[:8]}.jpg"
        )

        rel = f"logs/{folder}/{date_folder}/{filename}"
        path = self.out / rel

        # 1. Crop must be verified before committing an event.
        self._write_crop_atomic(path, ev.crop)

        try:
            # 2. Commit database row.
            self.db.execute(
                """
                INSERT INTO events(
                    face_id, event, video_time_s,
                    x1, y1, x2, y2, crop, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev.face_id,
                    ev.event,
                    t,
                    *bbox,
                    rel,
                    now_iso(),
                ),
            )

            self.db.commit()

        except Exception:
            self.db.rollback()

            if path.exists():
                path.unlink()

            raise

        # 3. Append recoverable JSONL record.
        line = {
            "face_id": ev.face_id,
            "event": ev.event,
            "video_time_s": t,
            "bbox": bbox,
            "crop": rel,
        }

        self._append_jsonl(line)

        # 4. Log event.
        self.log.info(
            "t=%.2f %s face_id=%d bbox=%s crop=%s",
            t,
            ev.event,
            ev.face_id,
            bbox,
            rel,
        )

    def flush(self):
        """Flush all currently pending storage operations."""
        self.jsonl.flush()
        self.db.commit()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()

        self.log.removeHandler(self._handler)
        self._handler.close()

    def save_frame(self, frame, ev):
        """Save a diagnostic full-frame image."""
        folder = (
            self.out
            / "logs"
            / "frames"
            / datetime.now().strftime("%Y-%m-%d")
        )
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / (
            f"{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        )

        temp = path.with_name(
            f"{path.stem}.{uuid.uuid4().hex}.tmp.png"
        )

        try:
            ok = cv2.imwrite(str(temp), frame)

            if not ok:
                raise IOError(f"Could not save frame: {temp}")

            os.replace(temp, path)

        finally:
            if temp.exists():
                temp.unlink()