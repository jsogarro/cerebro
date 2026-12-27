"""In-stack OTLP/HTTP trace receiver for e2e verification."""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue
from opentelemetry.proto.trace.v1.trace_pb2 import Span

DEFAULT_LOG_PATH = Path(tempfile.gettempdir()) / "otlp-spans.jsonl"


def _decode_any_value(value: AnyValue) -> Any:
    kind = value.WhichOneof("value")
    if kind == "array_value":
        return [_decode_any_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return {kv.key: _decode_any_value(kv.value) for kv in value.kvlist_value.values}
    if kind == "bytes_value":
        return value.bytes_value.hex()
    if kind in {"string_value", "bool_value", "int_value", "double_value"}:
        return getattr(value, kind)
    return None


def _decode_attributes(kvs: Any) -> dict[str, Any]:
    return {kv.key: _decode_any_value(kv.value) for kv in kvs}


def _span_kind_name(kind: int) -> str:
    try:
        name = Span.SpanKind.Name(kind)
    except ValueError:
        return "UNSPECIFIED"
    return name.removeprefix("SPAN_KIND_")


def decode_export_request(payload: bytes) -> list[dict[str, Any]]:
    req = ExportTraceServiceRequest()
    req.ParseFromString(payload)
    records: list[dict[str, Any]] = []
    for rs in req.resource_spans:
        res_attrs = _decode_attributes(rs.resource.attributes)
        service_name = str(res_attrs.get("service.name", ""))
        for ss in rs.scope_spans:
            records.extend(
                {
                    "trace_id": span.trace_id.hex(),
                    "span_id": span.span_id.hex(),
                    "parent_span_id": span.parent_span_id.hex(),
                    "name": span.name,
                    "kind": _span_kind_name(span.kind),
                    "start_unix_nano": span.start_time_unix_nano,
                    "end_unix_nano": span.end_time_unix_nano,
                    "attributes": _decode_attributes(span.attributes),
                    "service_name": service_name,
                }
                for span in ss.spans
            )
    return records


class OtlpSinkServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        log_path: Path = DEFAULT_LOG_PATH,
    ) -> None:
        super().__init__(server_address, handler_class)
        self.log_path = log_path
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def record_spans(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        with self._lock:
            self.spans.extend(items)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                for item in items:
                    fh.write(json.dumps(item, sort_keys=True) + "\n")

    def query_spans(
        self, *, run_id: str | None = None, trace_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            results = list(self.spans)
        if run_id is not None:
            results = [
                s
                for s in results
                if s["attributes"].get("cerebro.run_id") == run_id
                or s["attributes"].get("run_id") == run_id
            ]
        if trace_id is not None:
            needle = trace_id.lower()
            results = [s for s in results if s["trace_id"] == needle]
        return results


class _OtlpHandler(BaseHTTPRequestHandler):
    server: OtlpSinkServer

    def log_message(self, fmt: str, *args: Any) -> None:
        _ = (fmt, args)

    def _send_json(self, status: int, body: Any) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/healthz":
            self._send_json(200, {"status": "ok"})
            return
        if parsed.path == "/spans":
            qs = parse_qs(parsed.query)
            run_id = qs.get("run_id", [None])[0]
            trace_id = qs.get("trace_id", [None])[0]
            self._send_json(
                200, self.server.query_spans(run_id=run_id, trace_id=trace_id)
            )
            return
        self._send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path != "/v1/traces":
            self._send_json(404, {"error": "not_found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        encoding = self.headers.get("Content-Encoding", "").strip().lower()
        if encoding == "gzip":
            try:
                raw = gzip.decompress(raw)
            except (OSError, EOFError, zlib.error):
                self._send_json(400, {"error": "invalid_gzip"})
                return
        elif encoding and encoding != "identity":
            self._send_json(400, {"error": "unsupported_encoding"})
            return

        try:
            spans = decode_export_request(raw)
        except DecodeError:
            self._send_json(400, {"error": "invalid_protobuf"})
            return

        self.server.record_spans(spans)
        reply = ExportTraceServiceResponse().SerializeToString()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-protobuf")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


def create_server(
    host: str = "",
    port: int = 4318,
    *,
    log_path: Path | None = None,
) -> OtlpSinkServer:
    resolved_log = log_path or Path(
        os.environ.get("OTLP_SINK_LOG_PATH", str(DEFAULT_LOG_PATH))
    )
    return OtlpSinkServer((host, port), _OtlpHandler, log_path=resolved_log)


def main() -> None:
    host = os.environ.get("OTLP_SINK_HOST", "")
    port = int(os.environ.get("OTLP_SINK_PORT", "4318"))
    server = create_server(host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
