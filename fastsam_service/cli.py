from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from pydantic import ValidationError
import yaml

from .config import ServiceConfig, load_service_config
from .secrets import redact_secrets
from .service import check_service_configuration, run_service


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fastsam3dbody-serve",
        description="Stream calibrated skeletal estimates from GStreamer over gRPC.",
    )
    parser.add_argument("--config", type=Path, help="Service YAML configuration")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate YAML, artifacts, calibration, and GStreamer topology, then exit",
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
    args = _parser().parse_args(argv)
    if args.print_config_schema:
        print(json.dumps(ServiceConfig.model_json_schema(), indent=2))
        return 0
    if args.config is None:
        _parser().error("--config is required unless --print-config-schema is used")

    try:
        loaded = load_service_config(args.config)
    except ValidationError as error:
        logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(message)s")
        logging.error("Invalid service configuration:\n%s", _validation_message(error))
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
            "Could not load service configuration: %s", redact_secrets(str(error))
        )
        return 2

    logging.basicConfig(
        level=getattr(logging, loaded.config.runtime.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        if args.check_config:
            rectifier = check_service_configuration(loaded)
            logging.info(
                "Configuration is valid; rectified output is %dx%d",
                rectifier.output_size[0],
                rectifier.output_size[1],
            )
            return 0
        asyncio.run(run_service(loaded))
        return 0
    except KeyboardInterrupt:
        return 0
    except BaseException as error:
        logging.error("Service failed: %s", redact_secrets(str(error)))
        logging.debug("Failure type: %s", type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
