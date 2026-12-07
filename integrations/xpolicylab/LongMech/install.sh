#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1/setup_policy_server.py" || ! -d "$1/policy" ]]; then
    echo 'Usage: install.sh /path/to/XPolicyLab' >&2
    exit 2
fi
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$script_dir/../../.." && pwd)"
xpl_root="$(cd "$1" && pwd)"
destination="$xpl_root/policy/LongMech"

if [[ ! -f "$repo/pyproject.toml" ]]; then
    echo 'Run install.sh from the LongRua-Mech source checkout.' >&2
    exit 2
fi
if [[ -e "$destination" && ! "$destination" -ef "$script_dir" ]]; then
    echo "Policy destination already exists at $destination" >&2
    exit 2
fi
python -m pip install "$repo" numpy pillow pyyaml 'mcp>=1.9,<2' uvicorn
if [[ ! -e "$destination" ]]; then
    mkdir "$destination"
    cp "$script_dir/"{__init__.py,model.py,deploy.py,deploy*.yml,*.sh,README.md} "$destination/"
fi
