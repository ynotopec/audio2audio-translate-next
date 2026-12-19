#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
k=(kubectl -n "${NAMESPACE:?}")
name=audio2audio-translate-next-gpu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git ls-files -z backend static | tar --null -T - -czf "$tmp/app.tgz"
rev=$(sha256sum "$tmp/app.tgz" | cut -c1-12)
"${k[@]}" create configmap "$name-$rev" --from-file="$tmp/app.tgz" --dry-run=client -o yaml | "${k[@]}" apply -f -
sed "s/__REV__/$rev/g" deploy/gpu.yaml | "${k[@]}" apply -f -
"${k[@]}" rollout status deployment/"$name" --timeout=420s
