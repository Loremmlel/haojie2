import { number, readSample, type Point } from './charts';

type Stages = Record<string, { count: number; ms: number }>;
type Interval = {
  time: number;
  seconds: number;
  backend: string;
  graph_mode: string;
  rust_every: number;
  batch: Record<string, { batches: number; requests: number }>;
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
type Report = { interval: Interval | null; events: Event[]; error: string | null };
const clock = (time: number) =>
  new Date(time * 1000).toLocaleTimeString('zh-CN', { hour12: false });
const ratio = (n: number, d: number) => (d ? number((100 * (n || 0)) / d) + '%' : '—');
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

export function RuntimeProfile({ data, points }: { data: Report; points: Point[] }) {
  const { interval, events, error } = data;
  if (!interval) return null;
  const { batch, graph, rust, host, stream, seconds } = interval;
  const requests = Object.values(batch).reduce((sum, row) => sum + row.requests, 0);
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
          {interval.graph_mode} · {number(requests / seconds, 0)} 请求/秒
        </span>
      </summary>
      {error && (
        <p className="eval-error" role="alert">
          剖析日志写入失败，{error}
        </p>
      )}
      <p className="eval-foot">
        {interval.backend} · {clock(interval.time)} 前 {number(seconds)} 秒 · 平均排队{' '}
        {number(requests ? ((interval.inference_queue_seconds ?? 0) * 1000) / requests : null, 2)}{' '}
        ms
      </p>
      {requests > 0 && (
        <div className="evaluation-table">
          <table aria-label="区间推理批量">
            <thead>
              <tr>
                <th>请求来源</th>
                <th>批次</th>
                <th>平均批量</th>
                <th>请求占比</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(batch).map(([name, row]) => (
                <tr key={name}>
                  <th scope="row">{labels[name] ?? name}</th>
                  <td>{number(row.batches, 0)}</td>
                  <td>{number(row.requests / row.batches)}</td>
                  <td>{ratio(row.requests, requests)}</td>
                </tr>
              ))}
            </tbody>
          </table>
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
                const gpu = point && Math.abs(point.t - event.time) <= 3 ? point.gpu : null;
                return (
                  <tr key={event.time}>
                    <th scope="row">{clock(event.time)}</th>
                    <td>
                      {labels[event.event]} · {number(event.updates, 0)}
                    </td>
                    <td>{number(event.ms)}</td>
                    <td>{typeof gpu === 'number' ? number(gpu, 0) + '%' : '—'}</td>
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
