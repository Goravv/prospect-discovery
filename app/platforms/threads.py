"""Threads: public @profiles via search API (the Threads API only covers the authenticated user's
own content plus keyword search of public posts for approved apps)."""
from app.platforms.base import Platform


class ThreadsPlatform(Platform):
    name = "Threads"
    site_filter = "site:threads.net"
