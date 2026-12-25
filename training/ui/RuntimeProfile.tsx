import { useMemo, useState } from 'react';
import { memoryActivity, number, readSample, type Point } from './charts';

type Stages = Record<string, { count: number; ms: number }>;
type BatchStats = {
  batches: number;
  requests: number;
  p50?: number;
  p95?: number;
  queue_ms?: number;
  queue_share?: number;
  timed_batches?: number;
  device_ms?: number;
  device_share?: number;
  delivered?: number;
  service_ms?: number;
};
type Interval = {
  time: number;
  seconds: number;
  backend: string;
  graph_mode: string;
  rust_every: number;
  inference_every?: number;
  batch: Record<string, BatchStats>;
  graph: Record<string, number>;
  rust: Stages;
  host: Stages;
  stream: Stages;
  inference_queue_seconds?: number;
};
type Event = {
  event: 'checkpoint' | 'stop' | 'publish';
  time: number;
  updates: number;
  ms: number;
  pause_ms?: number;
};
type Report = {
  interval: Interval | null;
  cumulative?: Interval | null;
  events: Event[];
  error: string | null;
};
const clock = (time: number) =>
  new Date(time * 1000).toLocaleTimeString('zh-CN', { hour12: false });
const ratio = (n: number, d: number) => (d ? number((100 * (n || 0)) / d) + '%' : '—');
const share = (value?: number) => (value == null ? '—' : ratio(value, 1));
const labels: Record<string, string> = {
  published: '当前版',
  frozen_small: '冻结小批',
  frozen_large: '冻结大批',
  checkpoint: '自动保存',
  stop: '停训保存',
  publish: '权重发布',
  decoder: '动作解码',
  actions: '动作生成',
  parameters: '参数展开',
  choice_witness: '合法选择预检',
  immediate_win: '直接胜招',
  pack_relations: '关系打包',
  search: '搜索',
  state_encoding: '状态编码',
  geometry: '几何关系',
  state_key: '状态键',
  rule_apply: '规则执行',
  transition: '状态转移',
  option_encoding: '候选编码',
  policy: '策略打分',
  commit_record: '提交记录',
  'inference.state.network_submit': '推理前向',
  'inference.state.native_pack': '原生打包',
  'inference.wait_ready': '等待推理回包',
  'training.forward_loss': '前向与损失',
  'training.backward': '反向与梯度复制',
  'training.optimizer': '优化器',
  'training.clip_grad': '梯度裁剪',
  'bridge.request_wait': '等待请求',
  'coordinator.receive_records': '接收对局记录',
  'coordinator.checkpoint': '保存检查点',
  'coordinator.replay_batch': '回放采样',
};

function stages(data: Stages, limit: number) {
  return Object.entries(data)
    .filter(([key]) => !key.startsWith('worker_'))
    .sort((a, b) => b[1].ms - a[1].ms)
    .slice(0, limit);
}

function progressAround(point: Point, next?: Point) {
  if (!next || next.gap || next.t - point.t > 15) return null;
  const before = point.status_time;
  const after = next.status_time;
  if (before == null || after == null || before > point.t || after <= point.t || after > next.t)
    return null;
  if (after - before > 15) return null;
  if (
    point.commands == null ||
    next.commands == null ||
    point.updates == null ||
    next.updates == null ||
    next.commands < point.commands ||
    next.updates < point.updates
  )
    return null;
  return {
    seconds: after - before,
    commands: next.commands - point.commands,
    updates: next.updates - point.updates,
  };
}

/** 只统计驱动实测的零值。相邻资源点可能复用同一份状态，不能据此推断停顿。 */
export function gpuZeroSamples(points: Point[], start: number, end: number) {
  const latest: { time: number; progress: ReturnType<typeof progressAround> }[] = [];
  let samples = 0;
  let zeros = 0;
  for (let i = points.length - 1; i >= 0; i--) {
    const point = points[i];
    if (point.gap || point.t <= start || point.t > end || !Number.isFinite(point.gpu)) continue;
    samples++;
    if (point.gpu !== 0) continue;
    zeros++;
    if (latest.length < 5)
      latest.push({ time: point.t, progress: progressAround(point, points[i + 1]) });
  }
  return { samples, zeros, latest };
}

export function RuntimeProfile({ data, points }: { data: Report; points: Point[] }) {
  const [scope, setScope] = useState('interval');
  const { events, error } = data;
  const cumulative = scope === 'cumulative' && data.cumulative != null;
  const interval = cumulative ? data.cumulative : data.interval;
  const end = interval?.time ?? 0;
  const start = end - (interval?.seconds ?? 0);
  const activity = useMemo(() => gpuZeroSamples(points, start, end), [points, start, end]);
  if (!interval) return null;
  const { batch, graph, rust, host, stream, seconds } = interval;
  const sources = Object.entries(batch);
  const batches = sources.reduce((sum, [, row]) => sum + (row.batches ?? 0), 0);
  const requests = sources.reduce((sum, [, row]) => sum + (row.requests ?? 0), 0);
  const queueMs = sources.every(([, row]) => row.queue_ms != null)
    ? sources.reduce((sum, [, row]) => sum + (row.queue_ms ?? 0), 0)
    : interval.inference_queue_seconds == null
      ? null
      : interval.inference_queue_seconds * 1000;
  const groups = [
    ['Rust', stages(rust, 5)],
    ['主机', stages(host, 4)],
    ['设备流', stages(stream, 8)],
  ] as const;
  return (
    <details className="evaluation learning-details">
      <summary>
        运行时剖析{' '}
        <span>
          {cumulative && '本次启动 · '}
          {interval.graph_mode} · {number(seconds > 0 ? requests / seconds : null, 0)} 请求/秒
        </span>
      </summary>
      {error && (
        <p className="eval-error" role="alert">
          剖析日志写入失败，{error}
        </p>
      )}
      <div className="profile-range eval-foot">
        {data.cumulative && (
          <select aria-label="剖析范围" value={scope} onChange={(e) => setScope(e.target.value)}>
            <option value="interval">最近区间</option>
            <option value="cumulative">本次启动</option>
          </select>
        )}
        <span>
          {interval.backend} · {clock(interval.time)} 前 {number(seconds)} 秒 · 平均排队{' '}
          {number(requests && queueMs != null ? queueMs / requests : null, 2)} ms
        </span>
      </div>
      {requests > 0 && (
        <div className="evaluation-table">
          <table
            className="batch-profile"
            aria-label={cumulative ? '本次启动推理批量' : '区间推理批量'}
          >
            <thead>
              <tr>
                <th>请求来源</th>
                <th>批次</th>
                <th>请求</th>
                <th>平均批量</th>
                <th>前向 ms</th>
                <th>排队 ms</th>
                <th>回包 ms/批</th>
              </tr>
            </thead>
            <tbody>
              {sources.map(([name, row]) => (
                <tr key={name}>
                  <th scope="row">
                    {labels[name] ?? name}
                    <small>
                      {row.timed_batches ? `计时 ${number(row.timed_batches, 0)} 批` : '未计时'}
                    </small>
                  </th>
                  <td>
                    {number(row.batches, 0)}
                    <small>{ratio(row.batches, batches)}</small>
                  </td>
                  <td>
                    {number(row.requests, 0)}
                    <small>{ratio(row.requests, requests)}</small>
                  </td>
                  <td>
                    {number(row.requests / row.batches)}
                    <small>
                      {number(row.p50)} / {number(row.p95)}
                    </small>
                  </td>
                  <td>
                    {number(row.device_ms, 2)}
                    <small>{share(row.device_share)}</small>
                  </td>
                  <td>
                    {number(row.queue_ms, 2)}
                    <small>{share(row.queue_share)}</small>
                  </td>
                  <td>
                    {number(
                      row.delivered && row.service_ms != null
                        ? row.service_ms / row.delivered
                        : null,
                      2,
                    )}
                    <small>{row.delivered ? `${number(row.delivered, 0)} 批` : '无数据'}</small>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="eval-foot">
            批量下方为 P50 / P95。排队按请求累加。回包为每批从提交到可回填的均值，不含排队。
            {(interval.inference_every ?? 1) > 1
              ? `每组每 ${interval.inference_every} 批计时一次，前向显示实测和，耗时占比按各组批数估算。`
              : '前向统计已完成的设备流计时。'}
          </p>
        </div>
      )}
      {graph.batches > 0 && (
        <p className="eval-foot">
          图复用 {ratio(graph.reuse, graph.batches)} · 冻结桶换权 {number(graph.switches ?? 0, 0)}{' '}
          次
          <br />
          有效槽位　实体 {ratio(graph.real_entities, graph.bucket_entities)} · 记录{' '}
          {ratio(graph.real_records, graph.bucket_records)} · 关系对{' '}
          {ratio(graph.real_pairs, graph.bucket_pairs)}
        </p>
      )}
      <div className="evaluation-table">
        <table aria-label="运行时阶段耗时">
          <thead>
            <tr>
              <th>阶段</th>
              <th>次数</th>
              <th>累计 ms</th>
              <th>均值 ms</th>
            </tr>
          </thead>
          <tbody>
            {groups.map(([group, rows]) =>
              rows.map(([name, row]) => (
                <tr key={group + name}>
                  <th scope="row" title={name}>
                    {group} · {labels[name] ?? name}
                  </th>
                  <td>{number(row.count, 0)}</td>
                  <td>{number(row.ms)}</td>
                  <td>{number(row.ms / row.count, 3)}</td>
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
      <p className="eval-foot">
        {interval.rust_every
          ? `Rust 每 ${interval.rust_every} 次推进采 1 次，排除工作线程外层与等待。`
          : '未收到 Rust 计时，请检查原生库版本。'}
        主机与 Rust 计独占耗时，设备流计抽样区间，可能含提交间隙。各组时间可重叠。
      </p>
      {activity.zeros > 0 && (
        <div className="evaluation-table">
          <p className="eval-foot">
            GPU 原始读数为 0% · {activity.zeros} / {activity.samples} 次采样
          </p>
          <table aria-label="GPU 零值附近的训练进度">
            <thead>
              <tr>
                <th>采样时间</th>
                <th>上报间隔 s</th>
                <th>命令增量</th>
                <th>更新增量</th>
                <th>邻近事件</th>
              </tr>
            </thead>
            <tbody>
              {activity.latest.map(({ time, progress }) => {
                const adjacent = events.find((e) => Math.abs(e.time - time) <= 3);
                return (
                  <tr key={time}>
                    <th scope="row">{clock(time)}</th>
                    <td>{number(progress?.seconds)}</td>
                    <td>{number(progress?.commands, 0)}</td>
                    <td>{number(progress?.updates, 0)}</td>
                    <td>{adjacent ? labels[adjacent.event] : '—'}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="eval-foot">
            最多列出最近五个零值。增量取采样前后两份上报，缺测显示「—」。邻近事件取最近八次发布和保存中在前后
            3 秒内开始的事件，时间接近不能确认因果。
          </p>
        </div>
      )}
      {events.length > 0 && (
        <div className="evaluation-table">
          <table aria-label="最近发布与保存">
            <thead>
              <tr>
                <th>开始时间</th>
                <th>事件</th>
                <th>耗时 ms</th>
                <th>邻近 GPU</th>
              </tr>
            </thead>
            <tbody>
              {events.map((event) => {
                const point = readSample(points, event.time);
                const nearby = point && Math.abs(point.t - event.time) <= 3 ? point : null;
                return (
                  <tr key={event.time}>
                    <th scope="row">{clock(event.time)}</th>
                    <td>
                      {labels[event.event]} · {number(event.updates, 0)}
                    </td>
                    <td>{number(event.ms)}</td>
                    <td className="profile-sensors">
                      {typeof nearby?.gpu === 'number' ? number(nearby.gpu, 0) + '%' : '—'}
                      {memoryActivity.map(({ key, label }) => {
                        const value = nearby?.[key];
                        return typeof value === 'number' ? (
                          <small key={key}>
                            {label} {number(value, 0)}%
                          </small>
                        ) : null;
                      })}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="eval-foot">
            发布计主机等待，保存计暂停与准备，均不含后台写盘。GPU 取开始前后 3 秒内最近采样。
          </p>
        </div>
      )}
    </details>
  );
}
