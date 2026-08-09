from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pydantic import ValidationError
import yaml

from fastsam_service.secrets import redact_secrets

from .app import check_client_configuration, run_client
from .config import ClientConfig, load_client_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fastsam3dbody-client",
        description=(
            "Preview a camera, send it as RTP/H.264 over UDP, and render the "
            "gRPC skeleton stream in an interactive 3D view."
        ),
    )
    parser.add_argument("--config", type=Path, help="Client YAML configuration")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate YAML, TLS files, and GStreamer topology, then exit",
    )
    parser.add_argument(
        "--print-config-schema",
        action="store_true",
        help="Print the strict JSON schema and exit",
    )
    return parser


def _validation_message(error: ValidationError) -> str:
    return json.dumps(
        error.errors(include_url=False, include_input=False),
        indent=2,
        default=str,
    )


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.print_config_schema:
        print(json.dumps(ClientConfig.model_json_schema(), indent=2))
        return 0
    if args.config is None:
        parser.error("--config is required unless --print-config-schema is used")

    try:
        loaded = load_client_config(args.config)
    except ValidationError as error:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        logging.error("Invalid client configuration:\n%s", _validation_message(error))
        return 2
    except yaml.YAMLError as error:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        mark = getattr(error, "problem_mark", None)
        location = (
            f" at line {mark.line + 1}, column {mark.column + 1}"
            if mark is not None
            else ""
        )
        logging.error("Invalid YAML%s", location)
        return 2
    except (OSError, ValueError) as error:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        logging.error(
            "Could not load client configuration: %s", redact_secrets(str(error))
        )
        return 2

    logging.basicConfig(
        level=getattr(logging, loaded.config.runtime.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        if args.check_config:
            check_client_configuration(loaded)
            logging.info(
                "Client configuration is valid; preview is %dx%d and gRPC target is %s",
                loaded.config.gstreamer.preview_width,
                loaded.config.gstreamer.preview_height,
                loaded.config.grpc.target,
            )
            return 0
        run_client(loaded)
        return 0
    except KeyboardInterrupt:
        return 0
    except BaseException as error:
        logging.error("Client failed: %s", redact_secrets(str(error)))
        logging.debug("Failure type: %s", type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
