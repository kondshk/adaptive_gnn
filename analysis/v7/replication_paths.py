"""Allow a clean replay next to the frozen results without moving prior outputs."""
import os
from pathlib import Path

ARCHIVE=Path(__file__).resolve().parents[2]/'results/v7/replication'
R=Path(os.environ.get('BB_REPLAY_DIR') or ARCHIVE).resolve()
CODES={72:'72_12_6',144:'144_12_12',288:'288_12_18'}
