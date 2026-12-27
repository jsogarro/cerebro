"""E2E control routes for reloading an isolated copy of the YAML model catalog."""

from __future__ import annotations

import atexit
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.ai_brain.config import model_config_manager
from src.ai_brain.config.model_config_manager import ConfigurationReloadError
from tests.e2e.stack_fixtures.control import control_router

_FILE_NAME_RE = re.compile(r"^[a-z]+\.yaml$")


class _CatalogFileUpdate(BaseModel):
    content: str


def _validated_path(catalog_dir: Path, name: str) -> Path:
    if not _FILE_NAME_RE.fullmatch(name):
        raise HTTPException(status_code=400, detail="invalid catalog file name")
    return catalog_dir / name


def _catalog_hashes(product: FastAPI) -> tuple[str | None, str | None]:
    service = getattr(product.state, "model_config_service", None)
    if (
        service is None
        or service.model_config_manager is None
        or service.masr_router is None
    ):
        raise HTTPException(
            status_code=503, detail="model_config_service not initialized"
        )
    manager_snapshot = service.model_config_manager.current_snapshot
    manager_hash = (
        manager_snapshot.catalog_hash if manager_snapshot is not None else None
    )
    router_hash = service.masr_router.get_catalog_snapshot().catalog_hash
    return manager_hash, router_hash


def install(product: FastAPI, control: FastAPI | None) -> None:
    """Copy the model catalog to a temp dir, rebind the default dir, and mount control routes."""
    if control is None:
        return

    source_dir = model_config_manager.DEFAULT_MODEL_CONFIG_DIR
    temp_root = Path(tempfile.mkdtemp(prefix="cerebro-e2e-model-catalog-"))
    catalog_dir = temp_root / "models"
    shutil.copytree(source_dir, catalog_dir)
    atexit.register(shutil.rmtree, str(temp_root), True)

    # Rebind before lifespan builds ModelConfigManager so edits stay isolated from the repo.
    model_config_manager.DEFAULT_MODEL_CONFIG_DIR = catalog_dir

    router = control_router()

    @router.get("/model-catalog")
    async def get_model_catalog() -> dict[str, Any]:
        manager_hash, router_hash = _catalog_hashes(product)
        files = sorted(
            p.name
            for p in catalog_dir.iterdir()
            if p.is_file() and _FILE_NAME_RE.fullmatch(p.name)
        )
        return {
            "manager_hash": manager_hash,
            "router_hash": router_hash,
            "files": files,
        }

    @router.get("/model-catalog/files/{name}")
    async def get_model_catalog_file(name: str) -> dict[str, str]:
        target = _validated_path(catalog_dir, name)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="catalog file not found")
        return {"name": name, "content": target.read_text(encoding="utf-8")}

    @router.put("/model-catalog/files/{name}")
    async def put_model_catalog_file(
        name: str, body: _CatalogFileUpdate
    ) -> dict[str, Any]:
        target = _validated_path(catalog_dir, name)
        encoded = body.content.encode("utf-8")
        target.write_bytes(encoded)
        return {"name": name, "bytes": len(encoded)}

    @router.post("/model-catalog/reload")
    async def reload_model_catalog() -> JSONResponse:
        service = getattr(product.state, "model_config_service", None)
        if (
            service is None
            or service.model_config_manager is None
            or service.masr_router is None
        ):
            raise HTTPException(
                status_code=503, detail="model_config_service not initialized"
            )
        try:
            await service.reload_configuration()
        except (ConfigurationReloadError, ValueError) as exc:
            manager_hash, router_hash = _catalog_hashes(product)
            return JSONResponse(
                status_code=409,
                content={
                    "error": "reload_rejected",
                    "detail": str(exc),
                    "manager_hash": manager_hash,
                    "router_hash": router_hash,
                },
            )
        manager_hash, router_hash = _catalog_hashes(product)
        return JSONResponse(
            status_code=200,
            content={
                "manager_hash": manager_hash,
                "router_hash": router_hash,
            },
        )

    control.include_router(router)
