"""fitting_core._refine rewritten by source transforms that stack: each
install adds its transform to the ones before (eg. restraints + scaled
minimize), and _refine is rebuilt from the original source with all of them"""

import inspect

from xrpd_toolbox.fit_engine import fitting_core

# patching fitting_core._refine is the point: the comparisons leave it unchanged
SOURCE = inspect.getsource(fitting_core._refine)  # noqa: SLF001
NAMES: dict = {}


def apply(transform, **names):
    """SOURCE = transform(SOURCE), names added to _refine's globals"""
    global SOURCE
    SOURCE = transform(SOURCE)
    NAMES.update(names)
    namespace = vars(fitting_core) | NAMES
    exec("from __future__ import annotations\n" + SOURCE, namespace)
    fitting_core._refine = namespace["_refine"]  # noqa: SLF001


def replace_minimize_branch(call):
    """a transform: _refine's optimize.minimize branch replaced by call"""

    def transform(source):
        start = source.index("        else:\n\n            def _objective")
        end = source.index("        x_final = np.asarray(result.x")
        return (
            source[:start]
            + "        else:\n            result = "
            + call
            + "\n\n"
            + source[end:]
        )

    return transform
