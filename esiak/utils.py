"""공용 유틸."""
from __future__ import annotations

import os


def ensure_dir(path: str) -> str:
    """디렉터리를 만든다. path(또는 상위 경로)가 아직 대상이 없는 심볼릭 링크여도(예: Google Drive 링크)
    링크가 가리키는 실제 경로를 만들어 FileExistsError 가 나지 않게 한다."""
    path = path or "."
    os.makedirs(os.path.realpath(path), exist_ok=True)
    return path
