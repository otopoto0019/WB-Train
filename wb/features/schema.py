"""Input identity compatible with checkpoints saved before the package migration."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from wb.environment.python_env import (
    VOCAB, RESOURCES, LEGACY_RESOURCES, UNIT_FIELDS, OPS, ZONES, PLAY_FORMS,
)
from wb.paths import ROOT, CARD_POOL


def native(x):
    return json.loads(json.dumps(x, ensure_ascii=False, allow_nan=False))


def digest(x):
    text = json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def source_hashes():
    # Preserve the legacy source identifier only for the verified split files.
    # Edits to any constituent change its identifier, including on Windows (LF-normalized).
    migration = json.loads(Path(__file__).with_name("schema_f7eba14.json").read_text(encoding="utf8"))
    result = {}
    for name, record in migration.items():
        actual = {}
        for path in record["files"]:
            content = (ROOT / path).read_text(encoding="utf-8-sig")
            actual[path] = hashlib.sha256(content.encode()).hexdigest()
        result[name] = record["legacy"] if actual == record["files"] else digest(actual)
    result["card_encoder"] = hashlib.sha256(
        (ROOT / "wb/models/cards.py").read_text(encoding="utf8").encode()).hexdigest()
    result["card_attention"] = hashlib.sha256(
        (ROOT / "wb/models/attention.py").read_text(encoding="utf8").encode()).hexdigest()
    return result


@lru_cache(maxsize=1)
def schema():
    manifest = native(dict(
        card_data_sha256=hashlib.sha256(CARD_POOL.read_bytes()).hexdigest(),
        vocab=sorted(VOCAB.items(), key=lambda item: item[1]),
        resources=RESOURCES, legacy_resources=LEGACY_RESOURCES, unit_fields=UNIT_FIELDS,
        ops=OPS, zones=ZONES, forms=PLAY_FORMS, sources=source_hashes(),
    ))
    return dict(manifest=manifest, sha256=digest(manifest))


# Verified H2 revisions. Phase 3 adds CLI and checkpoint options without changing H2.
PHASE_ONE = "099649e34ed47f0045b49a6d275ae4e1ee18e70e4954826e93b87f018543c02a"
PHASE_TWO = "4e76babc18087f4c0e9c3b5e41f02fd0247ef8bdeb23283a8493fa9aad86fd81"
PHASE_THREE = "e3714bdd59f6c50ce2c77a01de42510a89fff62000d4993b5194eb021724a277"
PHASE_FIVE = "e6cc8e910387cd4dfaf564660f9a9581e272eb9b435d54eb8c942e32e9ee71b5"
PHASE_SIX = "0d66ee533398317bf52ab31e587c590f512bc910c781ad52621d7ed18540fc0f"


def compatible(saved, *, legacy=False):
    current = schema()["sha256"]
    previous = (PHASE_TWO, PHASE_THREE, PHASE_FIVE)
    return (saved == current or
            (current == PHASE_SIX and (saved in previous or (legacy and saved == PHASE_ONE))))
