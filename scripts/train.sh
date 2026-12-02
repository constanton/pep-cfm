#!/usr/bin/env bash
set -euo pipefail

exec python -m pep_cfm.train "$@"
