"""Bridge blocking stdin to the CLI driver with asyncio, outside simulated time.

Only the driver consumes this queue. The reader callback never signals the world clock.
"""

import sys
from asyncio import Queue, get_running_loop, wait_for
from threading import Event, Thread
from typing import TextIO


class TerminalInput:
    def __init__(self, stream: TextIO | None = None) -> None:
        source = sys.stdin if stream is None else stream
        self._queue: Queue[str | Exception | None] = Queue()
        self._closed = Event()
        self._eof = False
        loop = get_running_loop()

        def deliver(item: str | Exception | None) -> None:
            if not self._closed.is_set():
                try:
                    loop.call_soon_threadsafe(self._queue.put_nowait, item)
                except RuntimeError:
                    # The CLI may have closed its event loop while readline was blocked.
                    if not loop.is_closed():
                        raise

        def read() -> None:
            try:
                while not self._closed.is_set():
                    line = source.readline()
                    if line == "":
                        deliver(None)
                        return
                    deliver(line.removesuffix("\n").removesuffix("\r"))
            except (OSError, ValueError) as error:
                deliver(error)

        Thread(target=read, name="humanctl-stdin", daemon=True).start()

    async def next_line(self, timeout: float) -> str | None:
        if self._eof:
            return None
        item = await wait_for(self._queue.get(), timeout)
        if isinstance(item, Exception):
            self._eof = True
            raise item
        if item is None:
            self._eof = True
        return item

    def close(self) -> None:
        self._closed.set()
