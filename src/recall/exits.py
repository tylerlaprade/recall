from __future__ import annotations

import os
import sys
import traceback
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable

NO_RESULTS = 1
USAGE = 2
BROKEN_INDEX = 3
DEGRADED_INDEX = 4
TRANSCRIPT_GONE = 5


def leave_with(run: Callable[[], int]) -> NoReturn:
    try:
        code = run()
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        code = 0
    except Exception as error:
        traceback.print_exc()
        raise SystemExit(BROKEN_INDEX) from error
    sys.exit(code)
