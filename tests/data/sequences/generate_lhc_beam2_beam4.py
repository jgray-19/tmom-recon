# /// script
# requires-python = ">=3.11"
# dependencies = ["pymadng-utils"]
# [tool.uv.sources]
# pymadng-utils = { path = "../../../../pymadng-utils", editable = true }
# ///
"""Make the beam-2 and beam-4 sequences of one LHC beam-2 optics with crossing angles."""

import shutil
import tempfile
from pathlib import Path

from pymadng_utils.madx.make_sequence import make_madx_sequence

MODEL = Path("/afs/cern.ch/work/j/jmgray/private/sgd-magnet-tuner/models/lhcb2_12cm")
OUT = Path(__file__).parent
NAMES = {False: "lhcb2_b2_crossing.seq", True: "lhcb2_b4_crossing.seq"}

for beam4, name in NAMES.items():
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        saved = make_madx_sequence(
            MODEL,
            seq_outdir=Path(tmp),
            beam4=beam4,
            post_optics_madx_files=[MODEL / "crossing_knobs_b2.madx"],
        )
        shutil.move(saved, OUT / name)
