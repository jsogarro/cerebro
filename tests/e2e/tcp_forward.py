"""Minimal async TCP forwarder for the egress-isolated e2e API edge."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import signal


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        if writer.can_write_eof():
            with contextlib.suppress(OSError):
                writer.write_eof()


async def _handle_client(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    target_host: str,
    target_port: int,
) -> None:
    try:
        upstream_reader, upstream_writer = await asyncio.open_connection(
            target_host, target_port
        )
    except OSError:
        client_writer.close()
        with contextlib.suppress(OSError):
            await client_writer.wait_closed()
        return

    try:
        await asyncio.gather(
            _pipe(client_reader, upstream_writer),
            _pipe(upstream_reader, client_writer),
        )
    finally:
        for writer in (upstream_writer, client_writer):
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()


async def _serve(
    listen_host: str, listen_port: int, target_host: str, target_port: int
) -> None:
    server = await asyncio.start_server(
        lambda r, w: _handle_client(r, w, target_host, target_port),
        host=listen_host,
        port=listen_port,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    async with server:
        await stop_event.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="TCP forwarder for e2e api-edge")
    parser.add_argument("--host", default="")
    parser.add_argument("--listen", type=int, required=True)
    parser.add_argument("--target", required=True, help="host:port")
    args = parser.parse_args()

    target_host, target_port_str = args.target.rsplit(":", 1)
    asyncio.run(_serve(args.host, args.listen, target_host, int(target_port_str)))


if __name__ == "__main__":
    main()
