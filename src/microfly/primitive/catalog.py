"""并发采集登记及精确配额冻结；不读取或重复哈希样本内容。"""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

from ..artifacts import save_json
from .data import MANIFEST_SCHEMA
from .trajectory import REPRESENTATION


class CaptureCatalog:
    """登记已原子写入的窗口；采集类型由构造任务给出。"""

    def __init__(self, directory, *, horizon_s, quotas):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.manifest = self.directory / 'manifest.json'
        self.connection = sqlite3.connect(self.directory / 'catalog.sqlite3', timeout=60, isolation_level=None)
        self.connection.execute('PRAGMA journal_mode=WAL')
        self.connection.execute('PRAGMA foreign_keys=ON')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS quotas (
                split TEXT NOT NULL, speed_band TEXT NOT NULL, category TEXT NOT NULL,
                target INTEGER NOT NULL CHECK(target > 0),
                registered INTEGER NOT NULL DEFAULT 0, windows INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(split, speed_band, category));
            CREATE TABLE IF NOT EXISTS scenes (
                id TEXT PRIMARY KEY, split TEXT NOT NULL, path TEXT NOT NULL UNIQUE);
            CREATE TABLE IF NOT EXISTS sequences (
                id TEXT PRIMARY KEY, split TEXT NOT NULL, speed_band TEXT NOT NULL,
                category TEXT NOT NULL, scene_id TEXT NOT NULL REFERENCES scenes(id),
                file TEXT NOT NULL UNIQUE, vehicle TEXT NOT NULL, frames INTEGER NOT NULL,
                labels INTEGER NOT NULL CHECK(labels > 0),
                FOREIGN KEY(split, speed_band, category) REFERENCES quotas(split, speed_band, category));
            CREATE INDEX IF NOT EXISTS sequence_quota ON sequences(split,speed_band,category);
        ''')
        normalized = sorted((str(split), str(band), str(category), int(target))
                            for (split, band, category), target in quotas.items())
        if (not normalized or any(split not in ('train', 'test', 'validation') or target <= 0
                                  for split, _, _, target in normalized)):
            raise ValueError('采集配额必须是正整数，且明确划分集合、速度档和构造类别。')
        with self._transaction():
            self.connection.execute('INSERT OR IGNORE INTO metadata VALUES (?, ?)', ('horizon_s', json.dumps(horizon_s)))
            saved_horizon = json.loads(self.connection.execute(
                'SELECT value FROM metadata WHERE key=?', ('horizon_s',)).fetchone()[0])
            if saved_horizon != horizon_s:
                raise ValueError('已有采集目录的预测时域不同。')
            existing = self.connection.execute('SELECT split,speed_band,category,target FROM quotas ORDER BY 1,2,3').fetchall()
            if existing and existing != normalized:
                raise ValueError('已有采集目录的配额不同，不能静默更改。')
            if not existing:
                self.connection.executemany('INSERT INTO quotas(split,speed_band,category,target) VALUES (?,?,?,?)', normalized)
        self.horizon_s = horizon_s

    @contextmanager
    def _transaction(self):
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            yield
        except BaseException:
            self.connection.rollback()
            raise
        else:
            self.connection.commit()

    def _relative_file(self, path, *, inside=False):
        path = Path(path).resolve(strict=True)
        if not path.is_file() or (inside and not path.is_relative_to(self.directory)):
            raise ValueError('样本须为采集目录中的完整文件，场景和机体须为现有文件。')
        return os.path.relpath(path, self.directory)

    def register(self, *, identifier, split, speed_band, category, scene_id, sequence,
                 scene, vehicle, frames, labels, skip_if_full=False):
        if not identifier or not scene_id or type(frames) is not int or type(labels) is not int or not 0 < labels <= frames:
            raise ValueError('登记记录的 ID、帧数或标签数无效。')
        sequence = self._relative_file(sequence, inside=True)
        scene, vehicle = self._relative_file(scene), self._relative_file(vehicle)
        values = (identifier, split, speed_band, category, scene_id, sequence, vehicle, frames, labels)
        with self._transaction():
            if self.connection.execute("SELECT value FROM metadata WHERE key='frozen'").fetchone():
                raise ValueError('清单已冻结，不能再登记数据。')
            previous = self.connection.execute('SELECT * FROM sequences WHERE id=?', (identifier,)).fetchone()
            if previous:
                if previous != values:
                    raise ValueError('同一窗口 ID 已登记为其他数据。')
                return False
            existing_scene = self.connection.execute('SELECT split,path FROM scenes WHERE id=?', (scene_id,)).fetchone()
            if existing_scene and existing_scene != (split, scene):
                raise ValueError('同一场景 ID 不能跨集合或指向不同几何。')
            self.connection.execute('INSERT OR IGNORE INTO scenes VALUES (?,?,?)', (scene_id, split, scene))
            actual_scene = self.connection.execute('SELECT id,split FROM scenes WHERE path=?', (scene,)).fetchone()
            if actual_scene != (scene_id, split):
                raise ValueError('同一场景文件不能以不同 ID 或集合重复登记。')
            quota = self.connection.execute('SELECT target FROM quotas WHERE split=? AND speed_band=? AND category=?',
                                            (split, speed_band, category)).fetchone()
            if quota is None:
                raise ValueError('窗口不属于任何已配置配额。')
            updated = self.connection.execute('UPDATE quotas SET registered=registered+?, windows=windows+1 '
                                              'WHERE split=? AND speed_band=? AND category=? '
                                              'AND registered+?<=target',
                                              (labels, split, speed_band, category, labels)).rowcount
            if not updated:
                if skip_if_full:
                    return False
                raise ValueError('本窗口会超出该类标签配额。')
            self.connection.execute('INSERT INTO sequences VALUES (?,?,?,?,?,?,?,?,?)', values)
        return True

    def contains(self, identifier):
        return self.connection.execute('SELECT 1 FROM sequences WHERE id=?', (identifier,)).fetchone() is not None

    def is_frozen(self):
        return self.connection.execute("SELECT 1 FROM metadata WHERE key='frozen'").fetchone() is not None

    def progress(self):
        rows = self.connection.execute('SELECT split,speed_band,category,target,registered,windows '
                                       'FROM quotas ORDER BY 1,2,3').fetchall()
        return [{'split': split, 'speed_band': band, 'category': category, 'target': target,
                 'registered_labels': count, 'windows': windows}
                for split, band, category, target, count, windows in rows]

    def freeze(self, *, schema=MANIFEST_SCHEMA, representation=REPRESENTATION):
        """仅全部配额满足时发布训练清单；写入中禁止并发登记。"""
        with self._transaction():
            progress = self.progress()
            if any(row['registered_labels'] != row['target'] for row in progress):
                raise ValueError('采集配额尚未全部达到，不能冻结或启动训练。')
            rows = self.connection.execute('''
                SELECT s.id,s.split,s.scene_id,s.file,c.path,s.vehicle,s.frames,s.labels
                FROM sequences s JOIN scenes c ON c.id=s.scene_id ORDER BY s.id
            ''').fetchall()
            entries = [dict(zip(('id','split','scene_id','file','scene','vehicle','frames','labels'), row)) for row in rows]
            payload = {'schema': schema, 'representation': representation,
                       'horizon_s': self.horizon_s, 'sequences': entries}
            if self.manifest.exists():
                if json.loads(self.manifest.read_text()) != payload:
                    raise ValueError('已有清单与当前登记数据不同；保留原文件。')
            else:
                save_json(self.manifest, payload)
            self.connection.execute("INSERT OR REPLACE INTO metadata VALUES ('frozen', 'true')")
        return self.manifest

    def close(self):
        self.connection.close()
