"""Linux page cache residency for the desktop Qwen PLE shard."""
import ctypes as C
import mmap
import os


def _resident_pages(mapping, pages):
    # mincore reads residency without faulting in the model. ACCESS_COPY permits
    # from_buffer to find the address. No writes or private page copies are needed.
    address = C.addressof(C.c_char.from_buffer(mapping))
    flags = (C.c_ubyte * pages)()
    if C.CDLL(None, use_errno=True).mincore(C.c_void_p(address), C.c_size_t(len(mapping)), flags):
        err = C.get_errno()
        raise OSError(err, os.strerror(err))
    return bytes(flags).count(b"\x01")


def table_pages(path, *, warm=False):
    """Return resident and total page counts. Only startup may populate the cache."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        pages = (len(mapping) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        resident = _resident_pages(mapping, pages)
        if warm and resident < pages:
            # The engine's initial preload precedes the large expert transfer.
            # Touch one byte per page after that transfer. A later explicit start
            # can also replenish reclaimed pages. Leave them reclaimable.
            mapping[::mmap.PAGESIZE]
            resident = _resident_pages(mapping, pages)
        return resident, pages
