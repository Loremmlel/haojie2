"""压缩依赖仅用于 Zstandard 快照和节省主存的关系矩阵。"""

try:
    from compression import zstd
except ImportError:
    try:
        from backports import zstd
    except ImportError:
        zstd = None
