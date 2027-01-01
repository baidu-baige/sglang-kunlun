from . import checkpoint_swa_fix  # noqa: F401
from . import common  # noqa: F401
from . import kunlun_hicache  # noqa: F401
from . import kunlun_hicache_dsa  # noqa: F401
from . import kunlun_hicache_mla  # noqa: F401
from . import oot_pool_seams  # noqa: F401
from . import swa_alloc  # noqa: F401

# Hook registration order matters:
# - mooncake_multi_rail BEFORE l3_nof so keep_cpu_affinity wraps setup_multi_rail
# - both BEFORE shared_host_kv_hooks so register_shared_buffer_span wraps
#   register_buffer_on_rails
# isort: off
from . import mooncake_multi_rail  # noqa: F401
from . import l3_nof  # noqa: F401
from . import shared_host_kv_hooks  # noqa: F401

# isort: on
