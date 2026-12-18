"""Start one B/C/D worker: ``python -m internal.agent --config configs/agent-b.json``."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sys

from internal.agent import WorkerConfig, build_runtime
from internal.llm import DeepSeekClient, LLMConfigurationError


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one B/C/D worker node")
    parser.add_argument(
        "--config", required=True, help="Path to an agent-b/c/d JSON config"
    )
    parser.add_argument("--host", default=None, help="Override coordinator_host")
    parser.add_argument(
        "--port", type=int, default=None, help="Override coordinator_port"
    )
    parser.add_argument("--log-level", default=None, help="Override log level")
    return parser.parse_args(argv)


async def _run(config: WorkerConfig, llm: DeepSeekClient) -> None:
    runtime = build_runtime(config, llm)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, runtime.stop)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        await runtime.run()
    finally:
        await llm.aclose()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = WorkerConfig.from_file(args.config)
    except (OSError, ValueError) as exc:
        print(f"error: cannot load config {args.config!r}: {exc}", file=sys.stderr)
        return 2

    updates: dict[str, object] = {}
    if args.host is not None:
        updates["coordinator_host"] = args.host
    if args.port is not None:
        updates["coordinator_port"] = args.port
    if args.log_level is not None:
        updates["log_level"] = args.log_level.upper()
    if updates:
        config = config.model_copy(update=updates)

    level = getattr(logging, config.log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger(__name__).debug("overrides: %s", updates)

    api_key = os.environ.get(config.llm.api_key_env, "")
    try:
        llm = DeepSeekClient(
            api_key,
            base_url=config.llm.base_url,
            model=config.llm.model,
            timeout_seconds=config.llm.timeout_seconds,
            max_retries=config.llm.max_retries,
            max_tokens=config.llm.max_tokens,
            temperature=config.llm.temperature,
        )
    except LLMConfigurationError as exc:
        print(
            f"error: {exc}. Set the environment variable {config.llm.api_key_env}.",
            file=sys.stderr,
        )
        return 2

    try:
        asyncio.run(_run(config, llm))
    except KeyboardInterrupt:
        print("worker interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
