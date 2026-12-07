#!/usr/bin/env bash
# Gera o requirements.txt (usado pelo Render) a partir do uv.lock.
# Rode depois de qualquer `uv lock` / `uv add`. O CI falha se ele estiver desatualizado.
set -euo pipefail
cd "$(dirname "$0")/.."
{
  echo "# GERADO a partir do uv.lock por scripts/export-requirements.sh (não edite à mão)."
  echo "# Existe só para o Render instalar com pip; a fonte da verdade é o uv.lock."
  uv export --frozen --no-dev --no-hashes --no-emit-project --no-header -q
} > requirements.txt
