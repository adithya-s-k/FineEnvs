"""FastAPI app: MCP tools over /ws and /mcp, and the task API."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

import concurrent.futures
import threading

import openenv.core.env_server.http_server as _hs
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation

from .environment import ENV_NAME, WideSecEnvironment


class _SharedPoolView(concurrent.futures.Executor):
    """OpenEnv gives every session its own one-thread executor: at ~600 concurrent agents that, plus vLLM and the
    trainer ranks, ran into the Job container's thread cap ("factory failed" before our code ran, 2026-12-06).
    Each session gets a view onto one shared pool instead; a session's calls are awaited one at a time, so its order
    is unchanged, and closing a session's view leaves the pool running."""

    _pool: concurrent.futures.ThreadPoolExecutor | None = None
    _lock = threading.Lock()

    def __init__(self, *args, **kwargs):
        pass

    @classmethod
    def _shared(cls) -> concurrent.futures.ThreadPoolExecutor:
        with cls._lock:
            if cls._pool is None:
                cls._pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=int(os.getenv("WIDESEC_SESSION_THREADS", "192")), thread_name_prefix="widesec-sess")
            return cls._pool

    def submit(self, fn, /, *args, **kwargs):
        return self._shared().submit(fn, *args, **kwargs)

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


if os.getenv("WIDESEC_SHARED_SESSION_POOL", "1") == "1":
    _hs.ThreadPoolExecutor = _SharedPoolView

app = create_app(WideSecEnvironment, CallToolAction, CallToolObservation, env_name=ENV_NAME,
                 max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "256")))


@app.on_event("startup")
async def _bigger_thread_pool() -> None:
    """Tool calls run in the default executor (sized to the CPU count); hundreds of agents need more threads."""
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=int(os.getenv("WIDESEC_THREADS", "256")), thread_name_prefix="widesec"))


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
