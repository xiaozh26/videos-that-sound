"""Audit Python file opens so inference cannot quietly reuse reference media.

This is a reproducibility check, not an operating-system security sandbox. Native
libraries may perform I/O without Python audit events. Source review and separate
pixel-recovery checks remain necessary.
"""
import os
from pathlib import Path
import sys


def install_reference_read_guard(root, output, allowed_model_paths=(), *, allowed_generated_sources=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    forbidden = (root/'data', root/'outputs')
    allowed = (output, *(Path(p).resolve() for p in allowed_model_paths))
    generated = tuple(Path(p).resolve() for p in allowed_generated_sources)
    if any(not path.is_file() or not path.is_relative_to(root) for path in generated):
        raise ValueError('Generated-source exceptions must name exact existing files inside the project')
    state = {'checked_python_reads':0, 'rejected_reads':[],
        'forbidden_reference_roots':[str(p.relative_to(root)) for p in forbidden],
        'allowed_output':str(output.relative_to(root)),
        'allowed_model_paths':[str(p.relative_to(root)) for p in allowed[1:]],
        'scope':'Python open audit events; not an OS sandbox or complete native-library I/O trace'}
    if generated:
        state['allowed_generated_source_files'] = [str(p.relative_to(root)) for p in generated]
        state['generated_source_reads'] = []

    def check(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if not any(path.is_relative_to(p) for p in forbidden):
            return
        mode, flags = args[1:3]
        # Output writes are allowed; attempted reads of references are rejected.
        reading = isinstance(mode, str) and ('r' in mode or '+' in mode)
        if mode is None and isinstance(flags, int):
            reading = (flags & os.O_ACCMODE) != os.O_WRONLY
        if not reading:
            return
        state['checked_python_reads'] += 1
        if path in generated:
            state['generated_source_reads'].append(str(path.relative_to(root)))
        elif not any(path == p or path.is_relative_to(p) for p in allowed):
            state['rejected_reads'].append(str(path.relative_to(root)))
            raise PermissionError('Reference media unavailable during this generation: '+str(path))

    sys.addaudithook(check)
    return state
