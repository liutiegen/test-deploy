#!/usr/bin/env bash
# Stage 2: build the image in ACR from the GitHub repo.
#
# The prompt's flow, in order:
#   1. 校验 available_source_registry 是否存在于现有制品订阅规则中
#   2. 通过 pull_base_image 策略把 base 镜像拉到 <target-registry>
#   3. 通过 build_target_image 策略在云镜像仓库构建目标镜像
#
# Steps 1 and 2 are already satisfied for vLLM 0.34.0: artifact subscription
# rule crasr-38x338pagxitp3jb (source docker.m.daocloud.io/vllm/vllm-openai)
# has already pulled tag v0.34.0 into test-llm-compressor/test -- verified by
# stage0 check `acr:base-image:v0.34.0`. This script re-verifies it rather than
# re-pulling: re-pulling a tag that is already there is a no-op that still costs
# a subscription task and 20 minutes of waiting.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
INSTANCE="${INSTANCE:-cri-49hkfmbw85y3jjt4}"
REPO_ID="${REPO_ID:-crr-ukrh0u27j4fbvfgv}"
REPO_NAME="${REPO_NAME:-repo-deploy}"
BRANCH="${BRANCH:-main}"
TAG="${TAG:-v1}"
DOCKERFILE="${DOCKERFILE:-src/docker/Dockerfile}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"

say() { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2; bash "$NOTIFY" "[test-deploy/stage2] FAILED: $*" 2>/dev/null; exit 1; }

say "1. source registry is a configured artifact-subscription source"
RULES=$(aliyun cr list-artifact-subscription-rule --instance-id "$INSTANCE" --region "$REGION" 2>/dev/null)
echo "$RULES" | jq -r '.Rules[]?|"  rule=\(.RuleId) src=\(.SourceDomain)/\(.SourceNamespaceName)/\(.SourceRepoName):\(.TagRegexp) -> \(.NamespaceName)/\(.RepoName)"'
SRC_OK=$(echo "$RULES" | jq -r '[.Rules[]?|select(.SourceDomain=="docker.m.daocloud.io")]|length')
[[ "$SRC_OK" -ge 1 ]] || die "no artifact-subscription rule with source docker.m.daocloud.io (config.stage2.available_source_registry)"

say "2. base image already mirrored into the target namespace"
TEST_REPO=$(aliyun cr list-repository --instance-id "$INSTANCE" --region "$REGION" 2>/dev/null \
             | jq -r '.Repositories[]?|select(.RepoName=="test")|.RepoId')
BASE_TAG_OK=$(aliyun cr list-repo-tag --instance-id "$INSTANCE" --repo-id "$TEST_REPO" --region "$REGION" 2>/dev/null \
             | jq -r '[.Images[]?|select(.Tag=="v0.34.0")]|length')
[[ "$BASE_TAG_OK" -ge 1 ]] || die "base image v0.34.0 not present in test-llm-compressor/test; run the pull_base_image strategy first"
echo "  base image test-llm-compressor/test:v0.34.0 present"

say "3. source-code repo binding"
aliyun cr get-repo-source-code-repo --instance-id "$INSTANCE" --repo-id "$REPO_ID" --region "$REGION" 2>/dev/null \
  | jq -c '{domain:.CodeRepoDomain,name:.CodeRepoName,ns:.CodeRepoNamespaceName,type:.CodeRepoType}' | sed 's/^/  /'

say "4. create build rule (Dockerfile at $DOCKERFILE, branch $BRANCH, tag $TAG)"
# A rule per (dockerfile, tag) pair: ACR records the rule and the build record
# references it, so the exact inputs of a build are reconstructable later.
RULE_OUT=$(aliyun cr create-repo-build-rule \
  --instance-id "$INSTANCE" --repo-id "$REPO_ID" \
  --dockerfile-location / --dockerfile-name "$DOCKERFILE" \
  --push-type GIT_BRANCH --push-name "$BRANCH" \
  --image-tag "$TAG" --platforms linux/amd64 \
  --region "$REGION" 2>&1)
echo "$RULE_OUT" | tee "$ART/build_rule.json" | jq -c . 2>/dev/null || cat "$ART/build_rule.json"
RULE_ID=$(echo "$RULE_OUT" | jq -r '.BuildRuleId // empty')
[[ -n "$RULE_ID" ]] || die "create-repo-build-rule returned no BuildRuleId: $RULE_OUT"

say "5. trigger build"
# The CR API intermittently returns `EOF` on a first call to a fresh rule.
# Retrying is correct here and NOT a silent-failure risk: a duplicate build on
# the same commit+tag is rejected by ACR with BUILD_SAME_BUILD_EXIST_ERROR, so a
# retry cannot produce two competing builds.
REC_ID=""
for attempt in 1 2 3 4 5; do
  REC_OUT=$(aliyun cr create-build-record-by-rule \
    --instance-id "$INSTANCE" --repo-id "$REPO_ID" --build-rule-id "$RULE_ID" \
    --region "$REGION" 2>&1)
  echo "$REC_OUT" > "$ART/build_record.json"
  REC_ID=$(echo "$REC_OUT" | jq -r '.BuildRecordId // empty' 2>/dev/null)
  [[ -n "$REC_ID" ]] && break
  if echo "$REC_OUT" | grep -q 'SAME_BUILD_EXIST'; then
    die "a build for this commit+tag already exists and is running/finished; bump TAG"
  fi
  echo "  attempt $attempt: $(echo "$REC_OUT" | jq -r '.message // .' 2>/dev/null | head -c 160)"
  sleep 8
done
echo "$REC_OUT" | jq -c . 2>/dev/null || cat "$ART/build_record.json"
[[ -n "$REC_ID" ]] || die "no BuildRecordId after 5 attempts: $REC_OUT"
echo "  build record: $REC_ID"

say "6. poll until terminal (SUCCESS / FAILED)"
bash "$ROOT/scripts/wait_build.sh" \
  --instance-id "$INSTANCE" --repo-id "$REPO_ID" --build-record-id "$REC_ID" \
  --region "$REGION" --poll-interval 45 --max-time 5400
RC=$?

if [[ $RC -ne 0 ]]; then
  say "7. build failed (rc=$RC) - fetching log for analysis"
  # Log length first, then read the tail: a build log can be thousands of
  # lines and dumping it whole hides the error.
  OFFSET=$(bash "$ROOT/scripts/lib/FindLastValidOffset.sh" \
             --InstanceId "$INSTANCE" --RepoId "$REPO_ID" \
             --BuildRecordId "$REC_ID" --Region "$REGION" 2>/dev/null \
           | grep 'Last valid offset' | grep -oE '[0-9]+$')
  echo "  last valid log offset: ${OFFSET:-unknown}"
  if [[ -n "${OFFSET:-}" ]]; then
    aliyun cr list-repo-build-record-log --instance-id "$INSTANCE" --repo-id "$REPO_ID" \
      --build-record-id "$REC_ID" --offset "$OFFSET" --region "$REGION" \
      > "$ART/build_log_tail.json" 2>&1
    jq -r '.Logs[]?.Content // empty' "$ART/build_log_tail.json" 2>/dev/null | tail -80 | tee "$ART/build_log_tail.txt"
  fi
  die "image build $REC_ID failed; see $ART/build_log_tail.txt"
fi

say "8. verify the produced image and its digest"
aliyun cr list-repo-tag --instance-id "$INSTANCE" --repo-id "$REPO_ID" --region "$REGION" 2>/dev/null \
  | jq -r --arg t "$TAG" '.Images[]?|select(.Tag==$t)|"  tag=\(.Tag) size=\(.ImageSize) digest=\(.Digest)"'

{
  echo "# Checklist - stage2 (image build)"
  echo
  echo "generated: $(date -u +%FT%TZ)"
  echo
  echo "| item | value |"
  echo "|---|---|"
  echo "| build rule | $RULE_ID |"
  echo "| build record | $REC_ID |"
  echo "| image | test-acr-business-registry.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/$REPO_NAME:$TAG |"
  echo "| in-cluster ref | test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/$REPO_NAME:$TAG |"
  echo "| dockerfile | $DOCKERFILE |"
  echo "| branch | $BRANCH |"
} > "$CK/stage2.md"

bash "$NOTIFY" "[test-deploy/stage2] image built: repo-deploy:$TAG (record $REC_ID)" 2>/dev/null
say "STAGE2 PASSED"
echo "TAG=$TAG RECORD=$REC_ID RULE=$RULE_ID" > "$ART/stage2.env"