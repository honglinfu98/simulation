# Shim package for running the wash-arm detector from a copy outside the home
# repo (home quota).  Submodules not present here resolve in the home repo.
import os as _os
__path__.append(_os.path.join(_os.environ.get("WASH_HOME_REPO", _os.path.expanduser("~/simulation")), "volume_set_mtpp"))
