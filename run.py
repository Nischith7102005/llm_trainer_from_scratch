"""Start Forge locally. The default port is 3000."""

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Forge: a local, from-scratch LLM trainer")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "3000")))
    parser.add_argument("--data-dir", default=os.environ.get("FORGE_DATA_DIR", "workspace"))
    args = parser.parse_args()
    os.environ["FORGE_DATA_DIR"] = args.data_dir
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
