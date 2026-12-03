#!/usr/bin/env bash
# Stage 3, part A: create the network + ACK cluster, then the GPU node pool at
# desired_size=0.
#
# Ordering rationale:
#   VPC -> 2 vSwitches (nodes / pods) -> cluster -> node pool (0 nodes)
#
# The node pool is created with desired_size=0 on purpose: creating it costs
# nothing, and the scale-up call is then the single deliberate spending
# decision. If scaling is what creates nodes, a bug in this script cannot leave
# a GPU node running -- it would have to reach an explicit scale call.
#
# GPU stock is re-verified here immediately before creating the pool, not just in
# stage0: stock in cn-shanghai moves by the hour, and creating a pool whose only
# instance type is sold out gives a pool stuck in a silent failure state.
set -uo pipefail

REGION="${REGION:-cn-shanghai}"
ZONE="${ZONE:-cn-shanghai-m}"
RG="${RG:-rg-aek7bjcc3u6muxa}"
ACR_INSTANCE="${ACR_INSTANCE:-cri-49hkfmbw85y3jjt4}"
CLUSTER_NAME="${CLUSTER_NAME:-dm-deploy-cluster}"
VPC_NAME="${VPC_NAME:-dm-deploy-vpc}"
KEYPAIR="${KEYPAIR:-dm_deploy_secret}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART="$ROOT/artifacts"; CK="$ROOT/checklists"; mkdir -p "$ART" "$CK" "$ROOT/logs"
NOTIFY="$ROOT/scripts/lib/notify.sh"
STATE="$ART/stage3a_state.env"; touch "$STATE"

say()  { printf '\n\033[36m== %s ==\033[0m\n' "$*"; }
log()  { echo "  $*"; }
die()  { printf '\033[31mFAIL: %s\033[0m\n' "$*" >&2
         bash "$NOTIFY" "[test-deploy/stage3a] FAILED: $*" 2>/dev/null; exit 1; }
save() { grep -q "^$1=" "$STATE" 2>/dev/null && sed -i "s|^$1=.*|$1=$2|" "$STATE" || echo "$1=$2" >> "$STATE"; }
load() { grep "^$1=" "$STATE" 2>/dev/null | tail -1 | cut -d= -f2-; }

say "0. GPU stock at $ZONE (re-verified, stock moves by the hour)"
# Checks the instance types actually configured, not a family prefix: the pool
# lists specific types, and a prefix match reported "no A10 stock" while the
# configured type was in fact available (the check was looking for gn7i while
# the config said gn7t).
WANT=$(cd "$ROOT" && python3 -c "import sys;sys.path.insert(0,'src');from common.config import GPU_INSTANCE_TYPES;print(','.join(GPU_INSTANCE_TYPES))")
STOCK_JSON=$(aliyun ecs describe-available-resource --biz-region-id "$REGION" --region "$REGION" \
  --destination-resource InstanceType --instance-charge-type PostPaid --zone-id "$ZONE" 2>/dev/null)
STOCK=$(echo "$STOCK_JSON" | jq -r --arg w "$WANT" '
  ($w|split(",")) as $want
  | [.AvailableZones.AvailableZone[].AvailableResources.AvailableResource[]
     .SupportedResources.SupportedResource[]?
     | select(.Value as $v | $want | index($v))
     | select(.Status=="Available") | .Value] | unique | join(",")')
log "configured types: $WANT"
log "available A10 types: ${STOCK:-none}"
[[ -n "$STOCK" ]] || die "none of [$WANT] in stock at $ZONE; pick another zone before creating the pool"
# Narrow the pool to what is actually in stock so the ESS has no reason to wait
# on a sold-out type.
GPU_TYPES_ALL="$WANT"
GPU_TYPES_STOCKED="$STOCK"

say "1. VPC"
VPC_ID=$(load VPC_ID)
if [[ -z "$VPC_ID" ]]; then
  VPC_ID=$(aliyun vpc describe-vpcs --biz-region-id "$REGION" --region "$REGION" 2>/dev/null \
    | jq -r --arg n "$VPC_NAME" '.Vpcs.Vpc[]?|select(.VpcName==$n)|.VpcId' | head -1)
fi
if [[ -z "$VPC_ID" ]]; then
  OUT=$(aliyun vpc create-vpc --biz-region-id "$REGION" --region "$REGION" \
        --cidr-block 10.188.0.0/16 --vpc-name "$VPC_NAME" \
        --resource-group-id "$RG" --description "test-deploy: vLLM fusion benchmark" 2>&1)
  VPC_ID=$(echo "$OUT" | jq -r '.VpcId // empty')
  [[ -n "$VPC_ID" ]] || die "create-vpc: $OUT"
fi
save VPC_ID "$VPC_ID"; log "VPC $VPC_ID"

say "2. vSwitches (node + pod)"
VSW_NODE=$(load VSW_NODE); VSW_POD=$(load VSW_POD)
mk_vsw() {  # mk_vsw <name> <cidr> -> id
  local name="$1" cidr="$2" id i out
  id=$(aliyun vpc describe-vswitches --biz-region-id "$REGION" --region "$REGION" --vpc-id "$VPC_ID" 2>/dev/null \
       | jq -r --arg n "$name" '.VSwitches.VSwitch[]?|select(.VSwitchName==$n)|.VSwitchId' | head -1)
  if [[ -z "$id" ]]; then
    # A freshly created VPC needs a moment before vSwitch creation succeeds; the
    # first attempt returns a generic failure with no useful message.
    for i in 1 2 3 4 5 6; do
      out=$(aliyun vpc create-vswitch --biz-region-id "$REGION" --region "$REGION" \
           --zone-id "$ZONE" --cidr-block "$cidr" --vpc-id "$VPC_ID" \
           --vswitch-name "$name" 2>&1)
      id=$(echo "$out" | jq -r '.VSwitchId // empty' 2>/dev/null)
      [[ -n "$id" ]] && break
      echo "    vswitch $name attempt $i: $(echo "$out" | head -c 200)" >&2
      sleep 10
    done
  fi
  echo "$id"
}
[[ -n "$VSW_NODE" ]] || VSW_NODE=$(mk_vsw dm-node-vsw 10.188.0.0/24)
[[ -n "$VSW_POD"  ]] || VSW_POD=$(mk_vsw dm-pod-vsw 10.188.1.0/24)
[[ -n "$VSW_NODE" && -n "$VSW_POD" ]] || die "failed to create vSwitches"
save VSW_NODE "$VSW_NODE"; save VSW_POD "$VSW_POD"
log "node vsw $VSW_NODE / pod vsw $VSW_POD"

say "3. ACK cluster"
CLUSTER_ID=$(load CLUSTER_ID)
if [[ -z "$CLUSTER_ID" ]]; then
  CLUSTER_ID=$(aliyun cs describe-clusters-v1 --region "$REGION" 2>/dev/null \
    | jq -r --arg n "$CLUSTER_NAME" '.clusters[]?|select(.name==$n)|.cluster_id' | head -1)
fi
if [[ -z "$CLUSTER_ID" ]]; then
  # ack.pro.small + terway ENITrunking, matching what this account's existing
  # clusters use. No ingress/ALB and no audit log: each addon is a control-plane
  # cost and a failure mode, and a single-GPU-pod workload needs neither.
  OUT=$(aliyun cs create-cluster \
    --addons name=metrics-server \
    --addons name=coredns \
    --addons '{"name":"terway-controlplane","config":"{\"ENITrunking\":\"true\"}"}' \
    --addons '{"name":"terway-eniip","config":"{\"IPVlan\":\"false\",\"NetworkPolicy\":\"false\",\"ENITrunking\":\"true\"}"}' \
    --addons name=csi-plugin \
    --addons name=managed-csiprovisioner \
    --addons '{"name":"storage-operator","config":"{\"CnfsOssEnable\":\"false\",\"CnfsNasEnable\":\"false\"}"}' \
    --addons '{"name":"ack-node-problem-detector","config":"{\"sls_project_name\":\"\"}"}' \
    --addons name=ack-node-local-dns \
    --addons name=ack-nvidia-device-plugin \
    --addons name=nginx-ingress-controller disabled=true \
    --api-audiences https://kubernetes.default.svc/ \
    --audit-log-config enabled=false \
    --cluster-spec ack.pro.small \
    --cluster-type ManagedKubernetes \
    --deletion-protection true \
    --enable-rrsa false \
    --endpoint-public-access true \
    --ip-stack ipv4 \
    --proxy-mode ipvs \
    --name "$CLUSTER_NAME" \
    --biz-region-id "$REGION" \
    --region "$REGION" \
    --resource-group-id "$RG" \
    --service-cidr 192.168.0.0/16 \
    --service-account-issuer https://kubernetes.default.svc/ \
    --snat-entry true \
    --timezone Asia/Shanghai \
    --vpcid "$VPC_ID" \
    --vswitch-ids "$VSW_NODE" \
    --pod-vswitch-ids "$VSW_POD" 2>&1)
  CLUSTER_ID=$(echo "$OUT" | jq -r '.cluster_id // empty')
  TASK_ID=$(echo "$OUT" | jq -r '.task_id // empty')
  [[ -n "$CLUSTER_ID" ]] || die "create-cluster: $OUT"
  save CLUSTER_CREATE_TASK "$TASK_ID"
  log "cluster $CLUSTER_ID creating (task ${TASK_ID:-n/a})"
  [[ -n "$TASK_ID" ]] || die "no task_id from create-cluster; cannot wait deterministically"
  bash "$ROOT/scripts/lib/WaitTask.sh" \
    --repeat-command "aliyun cs describe-task-info --task-id $TASK_ID --region $REGION" \
    --condition '"state":[ ]?"fail"|"state":[ ]?"success"' \
    --poll-interval 30 --max-time 3000 > "$ART/cluster_create_task.json" 2>&1 \
    || die "cluster creation task did not succeed; see $ART/cluster_create_task.json"
  grep -qE '"state":[ ]?"success"' "$ART/cluster_create_task.json" \
    || die "cluster creation task ended in fail"
fi
save CLUSTER_ID "$CLUSTER_ID"; log "cluster $CLUSTER_ID"

say "4. kubeconfig"
mkdir -p ~/.kube
KC="$HOME/.kube/config_${CLUSTER_ID}"
aliyun cs describe-cluster-user-kubeconfig --cluster-id "$CLUSTER_ID" \
  --private-ip-address false --region "$REGION" 2>/dev/null | jq -r '.config' > "$KC"
[[ -s "$KC" ]] || die "kubeconfig is empty"
chmod 600 "$KC"; save KUBECONFIG_PATH "$KC"

say "5. kubectl talks to the API server"
for i in $(seq 1 30); do
  if kubectl --kubeconfig "$KC" get nodes >/dev/null 2>&1; then break; fi
  sleep 20
done
kubectl --kubeconfig "$KC" version --short 2>/dev/null | sed 's/^/  /'
kubectl --kubeconfig "$KC" get ns default >/dev/null 2>&1 \
  || die "kubectl cannot reach $CLUSTER_ID"
log "API reachable"

bash "$NOTIFY" "[test-deploy/stage3a] cluster $CLUSTER_ID ready (0 nodes, no compute cost yet)" 2>/dev/null
say "STAGE3A PASSED"
cat "$STATE" | sed 's/^/  /'