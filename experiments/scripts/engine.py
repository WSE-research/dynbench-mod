"""A small asynchronous engine for the experiments (2026-11-05): waiting for
DBpedia must not keep the local LLM idle.

The work is blocking code (`_llm.chat`, `compare_results.run`, slice
queries); the engine runs it in worker threads, each kind of resource on its
own *lane*:

- a lane admits at most `concurrency` calls at a time (the LLM server: 1,
  one request at a time; DBpedia: 1, with `compare_results.Endpoint`'s
  delay between queries, so `Endpoint`/`Cache` are never used by two
  threads at once), optionally `interval` seconds apart;
- waiting calls are started in order of their `key`, and calls of the
  lane's last `group` first (`affinity`): the LLM keeps answering questions
  of the base query whose slice is in its prompt cache before switching to
  another base query (prompts: slice first, question last; a switch costs
  the prefix);
- lanes are independent: while the DBpedia lane scores answer k or fetches
  the next base query's slice, the LLM lane answers question k + 1.

Code running in a worker thread (e.g. the SPARQL judge's loop, which calls
the model) reaches a lane through `Lane.blocking(...)`.

    eng = Engine(llm=Lane("llm"), kg=Lane("kg"))
    async def base(i, rows):
        kg = await eng.kg.call(make_slice, rows, endpoint, key=(i,))
        async def one(j, row):
            raw = await eng.llm.call(chat, model, prompt(kg, row), key=(i, j), group=i)
            return await eng.kg.call(score, row, raw, key=(i, j))
        return await asyncio.gather(*(one(j, r) for j, r in enumerate(rows)))
    results = eng.run(eng.window(base, items, size=3))
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable


@dataclass(order=True)
class _Waiter:
    rank: tuple
    seq: int
    group: Any = field(compare=False)
    ready: asyncio.Future = field(compare=False)


class Lane:
    """Blocking calls of one resource, `concurrency` at a time, in key order."""

    def __init__(self, name: str, concurrency: int = 1, interval: float = 0.0, affinity: bool = True):
        self.name, self.concurrency, self.interval, self.affinity = name, concurrency, interval, affinity
        self._waiting: list[_Waiter] = []
        self._running = 0
        self._last_group: Any = None
        self._last_start = 0.0
        self._seq = itertools.count()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_thread: int | None = None
        self.executor: ThreadPoolExecutor | None = None
        self.stats = {"calls": 0, "busy_seconds": 0.0, "wait_seconds": 0.0}

    def _dispatch(self) -> None:
        while self._running < self.concurrency and self._waiting:
            if self.affinity and self._last_group is not None:
                # the last group's calls first, then key order
                best = min(self._waiting, key=lambda w: (w.group != self._last_group, w.rank, w.seq))
                self._waiting.remove(best)
                heapq.heapify(self._waiting)
            else:
                best = heapq.heappop(self._waiting)
            self._running += 1
            if best.group is not None:
                self._last_group = best.group
            best.ready.set_result(None)

    async def call(self, fn: Callable[..., Any], *args: Any, key: tuple = (), group: Any = None, **kwargs: Any) -> Any:
        """Run `fn(*args, **kwargs)` in a worker thread when the lane admits it."""
        assert self.loop is not None, f"lane {self.name} is not attached to a running Engine"
        queued = time.monotonic()
        waiter = _Waiter(tuple(key), next(self._seq), group, self.loop.create_future())
        heapq.heappush(self._waiting, waiter)
        self._dispatch()
        await waiter.ready
        try:
            if self.interval:
                pause = self.interval - (time.monotonic() - self._last_start)
                if pause > 0:
                    await asyncio.sleep(pause)
            self._last_start = started = time.monotonic()
            self.stats["wait_seconds"] += started - queued
            result = await self.loop.run_in_executor(self.executor, lambda: fn(*args, **kwargs))
            self.stats["busy_seconds"] += time.monotonic() - started
            self.stats["calls"] += 1
            return result
        finally:
            self._running -= 1
            self._dispatch()

    def blocking(self, fn: Callable[..., Any], *args: Any, key: tuple = (), group: Any = None, **kwargs: Any) -> Any:
        """`call` from a worker thread (not the event loop's): blocks until done."""
        assert self.loop is not None and threading.get_ident() != self.loop_thread, "blocking() is for worker threads"
        return asyncio.run_coroutine_threadsafe(self.call(fn, *args, key=key, group=group, **kwargs),
                                                self.loop).result()


class Engine:
    """Lanes by name (`eng.llm`, `eng.kg`, ...), one event loop, one thread pool."""

    def __init__(self, workers: int = 256, **lanes: Lane):
        self.lanes = lanes
        self.workers = workers
        self.loop: asyncio.AbstractEventLoop | None = None
        self.executor: ThreadPoolExecutor | None = None

    def __getattr__(self, name: str) -> Lane:
        lanes = self.__dict__.get("lanes", {})
        if name in lanes:
            return lanes[name]
        raise AttributeError(name)

    async def thread(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run blocking code that uses no lane directly (it may use `Lane.blocking`)."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, lambda: fn(*args, **kwargs))

    async def window(self, worker: Callable[[Any], Awaitable[Any]], items: Iterable[Any] | AsyncIterator[Any],
                     size: int = 3) -> list[Any]:
        """`worker(item)` for every item, at most `size` in flight (bounded look-ahead:
        e.g. slices of the next base queries fetched while the LLM answers this one).
        Results in completion order."""
        results, running = [], set()

        async def items_iter():
            if hasattr(items, "__aiter__"):
                async for it in items:  # type: ignore[union-attr]
                    yield it
            else:
                for it in items:  # type: ignore[union-attr]
                    yield it

        async for item in items_iter():
            running.add(asyncio.ensure_future(worker(item)))
            if len(running) >= size:
                done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                results += [d.result() for d in done]
        if running:
            done, _ = await asyncio.wait(running)
            results += [d.result() for d in done]
        return results

    async def _main(self, coro: Awaitable[Any]) -> Any:
        self.loop = asyncio.get_running_loop()
        self.executor = ThreadPoolExecutor(self.workers, thread_name_prefix="engine")
        for lane in self.lanes.values():
            # a lane runs its calls on threads of its own: the shared pool may be full of
            # threads blocked in `Lane.blocking`, waiting for this very lane (a deadlock, 2026-11-05)
            lane.loop, lane.loop_thread = self.loop, threading.get_ident()
            lane.executor = ThreadPoolExecutor(lane.concurrency, thread_name_prefix=f"lane-{lane.name}")
        try:
            return await coro
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)
            for lane in self.lanes.values():
                lane.executor.shutdown(wait=False, cancel_futures=True)

    def run(self, coro: Awaitable[Any]) -> Any:
        return asyncio.run(self._main(coro))

    def report(self) -> str:
        return ", ".join(f"{n}: {l.stats['calls']} calls, busy {l.stats['busy_seconds']:.0f} s, "
                         f"queued {l.stats['wait_seconds']:.0f} s" for n, l in self.lanes.items())
