"""Frame-aware file namespaces: a Path whose `/` renames the child file, so the v2-v4 step-3 code (which builds
its cache and output names as `CACHE / "step1_passes.parquet"`) reads and writes the contact-frame versions
(step1c_*, step2c_*, step3v5_*) without being edited. The v1-v4 files are never written through a redirected path.

Rules: a name in KEEP is unchanged; a name in EXACT is renamed; otherwise the first matching prefix in PREFIX is
replaced. The classes are module-level so that they pickle for the process pools.
Every rename is explicit at run time: the first time a class renames a name, the pair is recorded in REDIRECTED and
written to stderr as `[frames] <Class>: <name> -> <renamed>` (see redirect_log()).
"""
import os
import sys
from pathlib import Path

# Contact-rule variant runs (scripts/step1c_contact_tol.py comparison): env AC_CONTACT_TAG = "" (default) or e.g.
# "_tie0" makes every contact-frame cache step1c<TAG>_ / step2c<TAG>_ / step3v5<TAG>_ (inherited by spawned workers).
TAG = os.environ.get("AC_CONTACT_TAG", "")

_Base = type(Path())
REDIRECTED: dict[tuple[str, str], str] = {}


def redirect_log() -> list[tuple[str, str, str]]:
    """(class, requested name, file actually used) for every rename made so far in this process."""
    return [(c, a, b) for (c, a), b in REDIRECTED.items()]


class _Redirect(_Base):
    KEEP: tuple = ()
    EXACT: dict = {}
    PREFIX: tuple = ()

    @classmethod
    def rename(cls, name: str) -> str:
        if name in cls.KEEP:
            return name
        if name in cls.EXACT:
            return cls.EXACT[name]
        for a, b in cls.PREFIX:
            if name.startswith(a):
                return b + name[len(a):]
        return name

    @classmethod
    def resolve_name(cls, name: str) -> str:
        new = cls.rename(name)
        if new != name and (cls.__name__, name) not in REDIRECTED:
            REDIRECTED[(cls.__name__, name)] = new
            print(f"[frames] {cls.__name__}: {name} -> {new}", file=sys.stderr, flush=True)
        return new

    def __truediv__(self, key):
        k = str(key)
        return _Base.__truediv__(self, k if ("/" in k or "\\" in k) else self.resolve_name(k))


_V5_CACHE_PREFIX = (("step1_", f"step1c{TAG}_"), ("step2_", f"step2c{TAG}_"), ("step3v2_ball_", f"step3v5{TAG}_ball_"),
                    ("step3v4_", f"step3v5{TAG}_"))
_V5_KEEP = ("step3v4_diag_lofted.parquet", "step3v4_diag_learned.pkl", "step1_pass_frame_rows.parquet")
# v4 artefacts that v5 must READ (fits, pass diag) are opened with the plain OUTPUT_DIR path, never through these.


class V5CachePath(_Redirect):
    """v5 fit: contact-frame caches, credible receptions for the destination model, v5 cache names."""
    KEEP = _V5_KEEP
    EXACT = {"step2_receptions.parquet": f"step3v5{TAG}_receptions_credible.parquet",
             "step3v3_dest_screen.parquet": f"step3v5{TAG}_v3screen.parquet"}
    PREFIX = _V5_CACHE_PREFIX


class LeakCachePath(_Redirect):
    """Leak check (v4 parameters frozen): contact-frame caches, all receptions (no v5 filter)."""
    KEEP = _V5_KEEP
    EXACT = {"step3v3_dest_screen.parquet": "step3v5_v3screen.parquet"}
    PREFIX = _V5_CACHE_PREFIX


class V5OutPath(_Redirect):
    """v5 outputs: step3v4_* -> step3v5_* (v4 outputs are read-only)."""
    KEEP = ("step3v4_resdiag_worst_cases_annotated.csv",)
    PREFIX = (("step3v4_", "step3v5_"),)


class V6OutPath(_Redirect):
    """v6 outputs and the v6-written cache files (pass diag, option psuccess): step3v4_* / step3v5_* -> step3v6_*.
    v6 READS the v5 caches through V5CachePath; nothing of v1-v5 is written through this."""
    KEEP = ("step3v4_resdiag_worst_cases_annotated.csv",)
    PREFIX = (("step3v4_", "step3v6_"), ("step3v5_", "step3v6_"))


class PretestContactCache(_Redirect):
    """Pre-tests on the contact frame: step1c caches, the frozen-v4 contact-frame OOF diag, v5prec_ caches."""
    KEEP = ("step1_pass_frame_rows.parquet",)
    EXACT = {"step3v4_pass_diag.parquet": "step3v5_leak_pass_diag.parquet"}
    PREFIX = (("step1_", "step1c_"), ("v5pre_", "v5prec_"))


class PretestContactOut(_Redirect):
    KEEP = ("step3v4_resdiag_worst_cases_annotated.csv",)
    PREFIX = (("step3v5_pretest_", "step3v5c_pretest_"),)


class V7OutPath(_Redirect):
    """v7 outputs and v7-written caches: step3v4_* / step3v5_* / step3v6_* -> step3v7_* (v1-v6 files are read only)."""
    KEEP = ("step3v4_resdiag_worst_cases_annotated.csv",)
    PREFIX = (("step3v4_", "step3v7_"), ("step3v5_", "step3v7_"), ("step3v6_", "step3v7_"))
