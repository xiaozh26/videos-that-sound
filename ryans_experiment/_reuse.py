"""Reuse an existing function unchanged, except for which helpers it calls.

Most of the original pipeline only needs one thing swapped: the readout, the
layout class, or a schema name. Instead of copying a 100-line function to change
one name, `with_globals` makes a new function object that runs the *same code*
but looks up selected global names in a private namespace. The original
function and module are never modified, so the existing pipeline is unaffected.

Decorators (for example `torch.inference_mode()`) are stripped by the unwrap;
re-apply them at the call site.
"""
import inspect
import types


def with_globals(function, **overrides):
    inner = inspect.unwrap(function)
    namespace = dict(inner.__globals__)
    unknown = sorted(name for name in overrides if name not in namespace)
    if unknown:
        # Guard against typos and upstream renames: only replace names the
        # original code actually uses.
        raise NameError(f'{inner.__qualname__} has no global named {unknown}')
    namespace.update(overrides)
    copy = types.FunctionType(inner.__code__, namespace, inner.__name__,
                              inner.__defaults__, inner.__closure__)
    copy.__kwdefaults__ = inner.__kwdefaults__
    copy.__doc__ = inner.__doc__
    copy.__qualname__ = inner.__qualname__
    return copy
