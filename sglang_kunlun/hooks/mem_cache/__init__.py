from . import checkpoint_swa_fix  # noqa: F401
from . import common  # noqa: F401
from . import kunlun_hicache  # noqa: F401
from . import kunlun_hicache_dsa  # noqa: F401
from . import kunlun_hicache_mla  # noqa: F401
from . import nvme_direct_store  # noqa: F401
from . import oot_pool_seams  # noqa: F401
from . import shared_host_kv_hooks  # noqa: F401
from . import swa_alloc  # noqa: F401

nvme_direct_store.register_nvme_direct_backend()
