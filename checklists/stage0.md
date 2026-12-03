# Checklist - stage0 (environment / resources / preconditions)

generated: 2026-12-03T12:29:21Z

| # | check | result | detail |
|---|---|---|---|
| 1 | cli:git | PASS | /usr/bin/git |
| 2 | cli:uv | PASS | /root/.local/bin/uv |
| 3 | cli:ossutil | PASS | /usr/bin/ossutil |
| 4 | cli:gh | PASS | /usr/bin/gh |
| 5 | cli:aliyun | PASS | /usr/local/bin/aliyun |
| 6 | cli:kubectl | PASS | /usr/local/bin/kubectl |
| 7 | cli:jq | PASS | /usr/bin/jq |
| 8 | aliyun:credentials | PASS | valid |
| 9 | resource-group:rg-aek7bjcc3u6muxa | PASS | exists |
| 10 | acr:instance:cri-49hkfmbw85y3jjt4 | PASS | status=RUNNING |
| 11 | acr:repo:crr-ukrh0u27j4fbvfgv | PASS | repo=test-llm-compressor/repo-deploy |
| 12 | acr:github-binding | PASS | domain=https://github.com repo=test-deploy type=GITHUB |
| 13 | github:liutiegen/test-deploy | PASS | accessible via gh |
| 14 | acr:base-image:v0.34.0 | PASS | repo=crr-bcqdjvq1iygwoxtf tag_hit=2 of 12.8.1-cudnn-runtime-ubuntu24.04 v0.34.0 __ACR_EE_BUILD_SERVICE_INTERNAL_IMAGE_CACHE train-sft-v2 stage1_2-finetune-v1-11271119 stage1_3-eval-v1-11271119 stage1_1-quant-v1-11271119 stage1_2-finetune-v2.0.0 stage1_1-quant-v2.0.0 stage1_3-eval-v2.0.0 stage1_3-eval-v1.0.0 stage1_2-finetune-v1.0.0 stage1_1-quant-v1.0.0 vllm-v0.34.0-base latest 12.8.1-cudnn-runtime-ubuntu22.04 12.8.1-cudnn-runtime-ubuntu20.04 3.11.18 cuda_ubuntu 3.14-alpine3.23 3.14-26.04_stable v1 |
| 15 | oss:bucket:bucket-deploy | PASS | readable |
| 16 | oss:bucket:bucket-training | PASS | readable |
| 17 | oss:bucket:test-llm-compressor | PASS | readable |
| 18 | oss:model-shards | PASS | found 4 of 4 |
| 19 | oss:model-size | PASS | safetensors=15231271888 bytes |
| 20 | oss:bench-dataset-cache | PASS | 14 arrow files |
| 21 | gpu:a10-stock@cn-shanghai-m | PASS | available=[ecs.gn7i-c16g1.4xlarge,ecs.gn7i-c8g1.2xlarge] |
| 22 | billing:balance | PASS | available=215.52 CNY |
| 23 | local:selftest | PASS | no-GPU import + arm-flag self test |
