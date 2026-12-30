# 单芯片 v6e / v5e Spot 补机

控制器每次只核对一次。它自己不常驻、不循环、不创建定时任务。可以在有权限的电脑上运行命令，也可以将同一入口部署为需要身份验证的 Cloud Run 服务。**初始状态暂停**。控制对象在 `gs://桶名/control/项目/节点.json`，与存档及启动包分开。

## 本地核对与开关

从仓库根目录使用独立的 Python 3.12 环境和[应用默认凭据](https://docs.cloud.google.com/docs/authentication/application-default-credentials)。下列项目名仅作示例。先核对节点、最新保存点、历史模型、两个启动包及当前公开单价。

```bash
python -m pip install -r training/spot/requirements.txt
export HAOJIE_PROJECT=my-training-project
python -m training.spot.main status
```

`status` 只读。看 `enabled`、`expires`（Unix 秒）、`remaining`、`ceiling` 和 `pending` 判断补机授权。`occupied` 表示项目里有同名节点，`backup_age_seconds` 是最近一次云端发布距今的秒数。节点健康时也要留意备份是否在更新。

以下是一次有限授权的用法。执行 `arm` 后，任何已有调用方都可在授权窗口内发起补机，`check` 也可能直接产生费用。示例授权两小时内至多成功开一台，每芯片每小时最高 0.60 美元。

```bash
python -m training.spot.main arm --hours 2 --starts 1 --ceiling 0.60
python -m training.spot.main check
```

若已在训练，且只打算在这台 Spot 被平台回收后补一台，可改用下面的授权。它记录当前唯一就绪的单芯片 v6e Spot 的区和创建时间，不设时限。只有节点已消失，且在原区查到该时间以后的内部回收审计事件，才允许补机。人工删除、暂时查不到节点或事件尚未写入时会留在 `awaiting-preemption`。此模式需要 Cloud Logging 的 `logging.logEntries.list` 权限。再次授权会替换原有授权。

```bash
python -m training.spot.main arm --after-preemption --starts 1 --ceiling 0.60
```

停止后续补机用 `python -m training.spot.main pause`。手动停训、删机或改用 GPU 前先暂停，并确认没有在途申请。暂停、次数耗尽和到期只阻止新申请，不会撤销已经登记的申请，也不会关闭正在付费的实例。限价按申请时的[公开 SKU](https://docs.cloud.google.com/billing/docs/reference/pricing-api/rest/v2beta/skus.price/get)筛选，不限制后续调价、总运行时长、存储、跨区流量或其他服务费用。

## 准备条件

- 默认桶名为 `项目名-haojie`，节点为 `haojie-tpu`，运行名为 `haojie-28m-colab`，训练账号为 `haojie-tpu@项目名.iam.gserviceaccount.com`。可在受信任的部署环境设置 `HAOJIE_BUCKET`、`HAOJIE_NODE`、`HAOJIE_RUN` 和 `HAOJIE_TPU_ACCOUNT`。所有调用端要使用同一控制对象。该节点名只给这个训练用，不要在其他区并行手动申请。
- 需要已有的[云端备份](../README.md#单芯片-tpu-与-cloud-storage)，包含 `runs/运行名/latest.json` 引用的快照和历史权重。新机使用临时系统盘，恢复最近已发布的版本。程序不从空权重开始。
- 默认 `HAOJIE_ENVIRONMENT=archive/v5e-20261227.tar.zst`。此归档也用于 v6e，在 `/mnt/haojie` 下解出 `tpu-bench/{python,venv,tools}`，包含 CPU PyTorch、JAX TPU 和 uv。虚拟环境依赖该绝对路径。默认 `HAOJIE_RELEASE=archive/colab-tpu-v6e-20261228-pipeline.tar.gz`，压缩包根目录包含 `training/haojie/` 和匹配的 `artifacts/native-target/release/libhaojie_native.so`。两个对象均由受信任的发布者维护。更换版本用新对象名，控制器把本次读取的对象代号传入[启动脚本](startup.sh)。
- 使用 Cloud TPU API 和 Cloud Billing API，在用量归属项目上启用并验证接口。控制账号需要在该项目列出节点、读取操作、创建节点、使用指定网络和代表指定训练账号运行实例的权限。只给它对运行目录和发布包的读权限、对指定控制对象的读写权限。替换对象需要创建及删除权限。
- 训练账号只读归档、列出对象并读写对应的 `runs/` 路径，不能写 `archive/` 或 `control/`。虚拟机使用默认 VPC 和外部 IP 访问服务及 Python 包源。启动脚本在普通用户下运行，使用单芯片 `v6e-1`、`v6e-ubuntu-2204`、`--resume --hardware-preset auto`。每 300 秒触发本地保存，写完立即后台上传。10 秒轮询用于失败重试和漏通知。正常停训立即保存并等待最后一次上传，强制回收时从最后成功发布的云档恢复。检查启动和训练日志可用 `journalctl -u haojie-train.service`。

## 原机内的故障处理

训练搜索中发现规则判胜但无法回查合法监督路径时，仅隔离该局，保留公开观察和命令诊断。其他解码错误仍然上报。服务按 TPU 所需配置 `LimitMEMLOCK=infinity`。异常退出后 systemd 等待 60 秒再启动，1 小时内最多启动 3 次，正常退出及手动停止不会重启。持续失败后需要核对日志和保存点。云端检查器只对符合授权的节点消失事件申请新机。

## 一次检查会做什么

1. 列出项目所有可用区的同名节点，包括创建中、异常和删除中的节点。任一区不可见、存在多个同名节点或已有节点时都不申请。节点就绪但云端清单缺失或 15 分钟未更新会报告 `stale-backup`，需要看训练日志，控制器不会删机。
2. 核对先前的创建操作。尚未完成时等待下一次调用。明确返回资源耗尽（代码 8）才退回次数并轮到下一区，权限错误停在 `blocked`。操作应答丢失时保留申请标识，能按节点标签认回；若持续 `unconfirmed`，先核对项目操作与审计日志，禁止直接重置再开。
3. 只在授权有效且空闲时请求当前美元单价。按价从低到高，同价优先 `us-central1-b`。只考虑 [Cloud TPU 支持的美国 v6e 区](https://docs.cloud.google.com/tpu/docs/regions-zones)。价格异常、缺包或缺存档均中止，绝不降级到按需实例。
4. 申请前用[对象代号前置条件](https://docs.cloud.google.com/storage/docs/request-preconditions)登记在途申请并扣掉一次机会。并发调用只有一个能写入，单次检查最多提交一次创建请求。收到操作编号后保存，后续检查再确认结果。

## 可选的私有 HTTP 入口

[Dockerfile](Dockerfile) 只打包控制器和启动模板。部署时使用独立的控制服务账号，保留 Cloud Run 的 IAM 调用验证。下面的发布命令需要额外的 Cloud Build、Artifact Registry 和 Cloud Run 权限，发布本身不设置定时触发。

```bash
gcloud run deploy haojie-spot --source training/spot --project "$HAOJIE_PROJECT" \
  --region us-central1 --no-allow-unauthenticated \
  --service-account "haojie-controller@$HAOJIE_PROJECT.iam.gserviceaccount.com" \
  --set-env-vars "HAOJIE_PROJECT=$HAOJIE_PROJECT" \
  --min-instances 0 --max-instances 1 --concurrency 1 --timeout 120s
```

按 [Cloud Scheduler 调用私有 Cloud Run](https://docs.cloud.google.com/run/docs/triggering/using-scheduler) 配置时，可每 15 分钟向服务地址加 `/check` 发一次空的 POST。OIDC 受众为服务根地址，调用账号仅需本服务的 `roles/run.invoker`。开关、项目、区、启动命令均不从 HTTP 请求读取。先保持暂停，确认匿名请求被拒绝、有权调用返回 `paused`，再按需要限次授权。需要用服务账号核对价格、归档和备份时，向 `/status` 发送已认证的 POST，只读查询不会申请资源。不要把服务公开到互联网或向请求体放入密钥。

本地故障演练使用 `python -B -m unittest training.tests.test_spot training.tests.test_gcs`，不访问真实云资源。

可选的 v5e 候选（HAOJIE_V5E_CEILING，默认 0 即不启用）与 v6e 共用同一个控制对象、剩余开机次数和节点名，按实时公开价格轮转。v5e 单芯片使用 v5litepod-1 / v5e-ubuntu-2204，自动硬件预设，90 秒保存；v6e 保持 300 秒保存。两个机型使用同一正式恢复点及当前发布包，均由 IAM 管理 cloud-platform scope，价格超过各自限价的区不申请。
