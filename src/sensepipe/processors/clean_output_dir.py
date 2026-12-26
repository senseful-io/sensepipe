# SPDX-FileCopyrightText: 2026 The SensePipe Authors
# SPDX-License-Identifier: Apache-2.0

"""``clean_output_dir``: the output folder checked, or emptied of sensepipe's own files."""

from __future__ import annotations

from typing import Literal

from sensepipe import RunContext, processor

from .common.context import needed, note, one_of


@processor("clean_output_dir")
def clean_output_dir(*, if_exists: Literal["keep", "fail", "clean"] = "keep", ctx: RunContext | None = None) -> None:
    """Check the output folder, or remove SensePipe's own files of earlier runs from it.

    The plan does the checking before anything runs. With ``fail``, it reports an error
    when the folder holds files. With ``clean``, it lists the files to remove, each unchanged
    since the run that wrote it, and the step removes them; a file that another program
    wrote or changed stays, and the plan says why.

    Parameters
    ----------
    if_exists : str, default "keep"
        What to do with files in the output folder: ``keep`` them, ``fail``, or ``clean``,
        which needs ``--allow-delete``.
    ctx : RunContext
        Given by the run. ``clean`` needs an active run, and ``sensepipe.context()`` gives
        none.

    Examples
    --------
    ```yaml
    - stage: Clean
      apply:
        - id: clean_output_dir
          params: {if_exists: clean}
    ```
    """
    if one_of("if_exists", if_exists, ("keep", "fail", "clean")) == "clean":
        removed = needed(ctx, "clean_output_dir").clean()
        note(ctx, f"removed {len(removed)} file(s) of earlier runs")
    else:
        note(ctx, f"if_exists: {if_exists}")
