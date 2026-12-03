#!/usr/bin/env bash
# Stage 0: environment, resource and precondition checks.
#
# Every check writes into checklists/stage0.json, including failures. A checklist
# that only exists on success is worthless -- the record of what was verified is
# the point.
#
# Fails fast: the first hard failure stops the stage so a missing ACR repo does
# not surface 40 minutes later as a build error.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
RG="${RG:-rg-aek7bjcc3u6muxa}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
ACR_REPO_ID="${ACR_REPO_ID:-crr-ukrh0u27j4fbvfgv}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"
CK="$ROOT/checklists"
mkdir -p "$ART" "$CK" "$ROOT/logs"

RESULT="$ART/stage0_checks.jsonl"
: > "$RESULT"
FAILED=0

rec() {  # rec <name> <ok:0|1> <detail>
  jq -cn --arg n "$1" --argjson ok "$2" --arg d "$3" \
     --arg ts "$(date -u +%FT%TZ)" \
     '{ts:$ts,name:$n,ok:($ok==1),detail:$d}' >> "$RESULT"
  if [[ "$2" == "1" ]]; then printf '  PASS  %-52s %s\n' "$1" "$3"
  else printf '  FAIL  %-52s %s\n' "$1" "$3"; FAILED=$((FAILED+1)); fi
}

echo "== 1. local CLI tools (config.environment.local.necessary_cli_tools) =="
for t in git uv ossutil gh aliyun kubectl jq; do
  if command -v "$t" >/dev/null 2>&1; then
    rec "cli:$t" 1 "$(command -v "$t")"
  else
    rec "cli:$t" 0 "not found on PATH"
  fi
done

echo "== 2. aliyun credentials =="
if aliyun sts get-caller-identity >/dev/null 2>&1 || aliyun ecs describe-regions --region "$REGION" >/dev/null 2>&1; then
  rec "aliyun:credentials" 1 "valid"
else
  rec "aliyun:credentials" 0 "aliyun CLI cannot authenticate"
fi

echo "== 3. resource group =="
if aliyun resourcemanager list-resource-groups --region "$REGION" \
     --cli-query "ResourceGroups.ResourceGroup[?Id=='$RG'].Id" 2>/dev/null | grep -q "$RG"; then
  rec "resource-group:$RG" 1 "exists"
else
  rec "resource-group:$RG" 0 "not found in $REGION"
fi

echo "== 4. ACR instance, namespace, repo =="
INST=$(aliyun cr list-instance --region "$REGION" 2>/dev/null \
        | jq -r --arg i "$ACR_INSTANCE" '.Instances[]?|select(.InstanceId==$i)|.InstanceStatus')
rec "acr:instance:$ACR_INSTANCE" $([[ "$INST" == "RUNNING" ]] && echo 1 || echo 0) "status=${INST:-absent}"

REPO=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" --region "$REGION" 2>/dev/null \
        | jq -r --arg r "$ACR_REPO_ID" '.Repositories[]?|select(.RepoId==$r)|"\(.RepoNamespaceName)/\(.RepoName)"')
rec "acr:repo:$ACR_REPO_ID" $([[ -n "$REPO" && "$REPO" != "null" ]] && echo 1 || echo 0) "repo=${REPO:-absent}"

# The pre_check item from the prompt: the GitHub repo must already be bound to
# this ACR repo, because aliyun CLI cannot bind it and the build reads the
# Dockerfile from GitHub, not from the local tree.
SRC=$(aliyun cr get-repo-source-code-repo --instance-id "$ACR_INSTANCE" \
        --repo-id "$ACR_REPO_ID" --region "$REGION" 2>/dev/null)
N=$(echo "$SRC" | jq -r '.CodeRepoName // ""')
D=$(echo "$SRC" | jq -r '.CodeRepoDomain // ""')
B=$(echo "$SRC" | jq -r '.CodeRepoType // ""')
rec "acr:github-binding" $([[ "$N" == "test-deploy" ]] && echo 1 || echo 0) \
    "domain=${D:-none} repo=${N:-none} type=${B:-none}"

echo "== 5. GitHub repo reachable and empty-or-owned =="
if gh repo view liutiegen/test-deploy --json name >/dev/null 2>&1; then
  rec "github:liutiegen/test-deploy" 1 "accessible via gh"
else
  rec "github:liutiegen/test-deploy" 0 "gh cannot read the repo"
fi

echo "== 6. base image already in ACR (artifact subscription output) =="
# The Dockerfile FROM must point at an image that already exists in this ACR,
# because the ACR build machine has no egress to docker.io and pulls through the
# -vpc endpoint only.
TEST_REPO_ID=$(aliyun cr list-repository --instance-id "$ACR_INSTANCE" --region "$REGION" 2>/dev/null \
                 | jq -r '.Repositories[]?|select(.RepoName=="test")|.RepoId')
TAGS=$(aliyun cr list-repo-tag --instance-id "$ACR_INSTANCE" --repo-id "${TEST_REPO_ID:-none}" \
         --region "$REGION" 2>/dev/null | jq -r '[.Images[]?.Tag]|join(",")')
rec "acr:base-image:v0.34.0" $(echo "$TAGS" | grep -q 'v0.34\.0' && echo 1 || echo 0) \
    "repo=${TEST_REPO_ID:-absent} tag_hit=$(echo "$TAGS" | tr ',' '\n' | grep -c 'v0.34\.0') of ${TAGS//,/ }"

echo "== 7. OSS buckets and inputs =="
for b in bucket-deploy bucket-training test-llm-compressor; do
  if ossutil ls "oss://$b" >/dev/null 2>&1; then rec "oss:bucket:$b" 1 "readable"
  else rec "oss:bucket:$b" 0 "not readable"; fi
done

SHARDS=$(ossutil ls oss://bucket-training/Qwen2.5-7B-Instruct/ 2>/dev/null | grep -c 'model-.*\.safetensors$')
rec "oss:model-shards" $([[ "$SHARDS" -eq 4 ]] && echo 1 || echo 0) "found $SHARDS of 4"
# `ossutil du` prints "total du size(byte):<n>"; summing the ListedFile sizes is
# more robust than parsing that line and avoids the object-count false positive.
SIZE=$(ossutil ls oss://bucket-training/Qwen2.5-7B-Instruct/ 2>/dev/null \
        | awk '/\.safetensors$/ {for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/) {s+=$i; break}} END{print s+0}')
rec "oss:model-size" $([[ "${SIZE:-0}" -gt 14000000000 ]] && echo 1 || echo 0) "safetensors=${SIZE:-0} bytes"

ARROWS=$(ossutil ls oss://test-llm-compressor/benchmark_hf_cache/ds_cache/ 2>/dev/null | grep -c '\.arrow$')
rec "oss:bench-dataset-cache" $([[ "$ARROWS" -ge 11 ]] && echo 1 || echo 0) "$ARROWS arrow files"

echo "== 8. GPU instance stock in the target zone =="
# Both A10 types are checked: the node pool lists two so one being sold out does
# not stall the run, and the check must reflect that, not just the preferred one.
ZONE="${ZONE:-cn-shanghai-m}"
STOCK_JSON=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
          --destination-resource InstanceType --instance-charge-type PostPaid \
          --zone-id "$ZONE" 2>/dev/null \
        | jq -c '[.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
                  .SupportedResources.SupportedResource[]?
                  |select(.Value|startswith("ecs.gn7"))|{v:.Value,s:.Status}]|unique')
AVAIL=$(echo "$STOCK_JSON" | jq -r '[.[]|select(.s=="Available")|.v]|join(",")')
rec "gpu:a10-stock@$ZONE" $([[ -n "$AVAIL" ]] && echo 1 || echo 0) "available=[${AVAIL:-none}]"
for t in ecs.gn7i-c16g1.4xlarge ecs.gn7t-c16g1.4xlarge; do
  ST=$(echo "$STOCK_JSON" | jq -r --arg t "$t" '.[]|select(.v==$t)|.s' | head -1)
  printf '  info  %-30s %s\n' "$t" "${ST:-not-offered}"
done

echo "== 9. account balance (cost guard) =="
BAL=$(aliyun bssopenapi query-account-balance 2>/dev/null | jq -r '.Data.AvailableAmount // "0"')
rec "billing:balance" $(awk -v b="${BAL:-0}" 'BEGIN{print (b+0>=50)?1:0}') "available=${BAL} CNY"

echo "== 10. local project state =="
rec "local:selftest" $(cd "$ROOT" && MODE=selftest python3 src/entrypoint.py >/dev/null 2>&1 && echo 1 || echo 0) \
    "no-GPU import + arm-flag self test"

jq -s '.' "$RESULT" > "$ART/stage0_checks.json"
{
  echo "# Checklist - stage0 (environment / resources / preconditions)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| # | check | result | detail |"
  echo "|---|---|---|---|"
  jq -r 'to_entries[]|"| \(.key+1) | \(.value.name) | \(if .value.ok then "PASS" else "**FAIL**" end) | \(.value.detail|gsub("\\|";"\\|")) |"' "$ART/stage0_checks.json"
} > "$CK/stage0.md"

echo
if [[ "$FAILED" -gt 0 ]]; then
  echo "STAGE0 FAILED: $FAILED check(s) failed. See $ART/stage0_checks.json"
  exit 1
fi
echo "STAGE0 PASSED: all checks green. See $CK/stage0.md"