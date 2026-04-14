"""FastAPI dependency injection helpers."""

from __future__ import annotations

from fastapi import Request

from lattice_engine.core.injection import DataInjectionService
from lattice_engine.dag.resolver import DAGResolver
from lattice_engine.execution.engine import ExecutionEngine
from lattice_engine.registry.registry import FunctionRegistry
from lattice_engine.workers.manager import WorkerManager


def get_engine(request: Request) -> ExecutionEngine:
    return request.app.state.engine


def get_registry(request: Request) -> FunctionRegistry:
    return request.app.state.registry


def get_worker_manager(request: Request) -> WorkerManager:
    return request.app.state.worker_manager


def get_dag_resolver(request: Request) -> DAGResolver:
    return request.app.state.dag_resolver


def get_injection_service(request: Request) -> DataInjectionService:
    return request.app.state.injection_service
