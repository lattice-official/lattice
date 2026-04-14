"""CLI entry point: ``python -m lattice_engine``."""

import uvicorn


def main() -> None:
    uvicorn.run(
        "lattice_engine.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
