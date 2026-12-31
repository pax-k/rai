"""Subprocess supervisor for `torchft` Lighthouse servers on the Coordinator VPS (ADR 0010)."""

from __future__ import annotations

import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import IO


@dataclass
class LighthouseHandle:
    swarm_id: str
    port: int
    url: str
    proc: subprocess.Popen[bytes] | None
    log_path: Path | None = None
    log_file: IO[bytes] | None = None


class LighthouseError(RuntimeError):
    """Raised when a TorchFT Lighthouse process cannot be allocated or started."""


class LighthouseManager:
    """Allocates ports in `[port_start, port_end]` and supervises `torchft.lighthouse` processes."""

    def __init__(
        self,
        *,
        advertise_host: str = "127.0.0.1",
        bind_host: str = "127.0.0.1",
        port_start: int = 29510,
        port_end: int = 29599,
        log_dir: Path | None = None,
        dry_run: bool = False,
    ) -> None:
        if port_start < 1024 or port_end < port_start:
            raise ValueError(f"invalid port range: {port_start}..{port_end}")
        self.advertise_host = advertise_host
        self.bind_host = bind_host
        self.port_start = port_start
        self.port_end = port_end
        self.log_dir = Path(log_dir) if log_dir is not None else Path(tempfile.gettempdir()) / "rai-lighthouse-logs"
        self.dry_run = dry_run
        self._lock = threading.Lock()
        self._handles: dict[str, LighthouseHandle] = {}

    def _allocate_port_locked(self) -> int:
        used = {h.port for h in self._handles.values()}
        for port in range(self.port_start, self.port_end + 1):
            if port in used:
                continue
            if self.dry_run or self._port_is_free(self.bind_host, port):
                return port
        raise LighthouseError(f"no free Lighthouse ports left in {self.port_start}..{self.port_end}")

    @staticmethod
    def _port_is_free(host: str, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return True
            except OSError:
                return False

    @staticmethod
    def build_command(port: int, *, min_replicas: int = 1, bind_host: str = "127.0.0.1") -> list[str]:
        binary = shutil.which("torchft_lighthouse")
        if binary:
            return [binary, "--bind", f"{bind_host}:{port}", "--min_replicas", str(min_replicas)]
        return [
            sys.executable,
            "-m",
            "torchft.lighthouse",
            "--bind",
            f"{bind_host}:{port}",
            "--min_replicas",
            str(min_replicas),
        ]

    def start(self, swarm_id: str, *, min_replicas: int = 1, port: int | None = None) -> LighthouseHandle:
        with self._lock:
            existing = self._handles.get(swarm_id)
            if existing is not None:
                return existing
            if port is not None:
                used = {h.port for h in self._handles.values()}
                if port in used:
                    raise LighthouseError(f"Lighthouse port {port} is already in use by another swarm")
                if not self.dry_run and not self._port_is_free(self.bind_host, port):
                    raise LighthouseError(f"Lighthouse port {port} is not free on {self.bind_host}")
                allocated_port = port
            else:
                allocated_port = self._allocate_port_locked()
            url = f"http://{self.advertise_host}:{allocated_port}"
            proc: subprocess.Popen[bytes] | None = None
            log_path: Path | None = None
            log_file: IO[bytes] | None = None
            if not self.dry_run:
                cmd = self.build_command(allocated_port, min_replicas=min_replicas, bind_host=self.bind_host)
                self.log_dir.mkdir(parents=True, exist_ok=True)
                safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in swarm_id)
                log_path = self.log_dir / f"lighthouse_{safe_name}.log"
                try:
                    log_file = log_path.open("ab")
                    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
                except OSError as exc:
                    if log_file is not None:
                        log_file.close()
                    raise LighthouseError(f"failed to start torchft lighthouse: {exc}") from exc
            handle = LighthouseHandle(
                swarm_id=swarm_id,
                port=allocated_port,
                url=url,
                proc=proc,
                log_path=log_path,
                log_file=log_file,
            )
            self._handles[swarm_id] = handle
            return handle

    def stop(self, swarm_id: str) -> bool:
        with self._lock:
            handle = self._handles.pop(swarm_id, None)
        if handle is None:
            return False
        try:
            if handle.proc is not None and handle.proc.poll() is None:
                handle.proc.terminate()
                try:
                    handle.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    handle.proc.kill()
        finally:
            if handle.log_file is not None:
                handle.log_file.close()
        return True

    def is_alive(self, swarm_id: str) -> bool:
        with self._lock:
            handle = self._handles.get(swarm_id)
        if handle is None:
            return False
        if self.dry_run:
            return True
        return handle.proc is not None and handle.proc.poll() is None

    def stop_all(self) -> None:
        with self._lock:
            swarm_ids = list(self._handles)
        for sid in swarm_ids:
            self.stop(sid)
