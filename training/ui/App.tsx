import { useEffect, useMemo, useRef, useState } from 'react';
import { Chart, memoryActivity, number, readSample, type Point, type Series } from './charts';
import { DeviceLoad } from './DeviceLoad';
import { RuntimeProfile } from './RuntimeProfile';
import { Evaluation, type EvaluationStatus } from './Evaluation';
import { LearningDiagnostics, ValueMonitor } from './ValueMonitor';

type Config = Record<string, number | string>;
type Edits = Record<string, { base: number | string; value: number | string }>;
type Field = {
  key: string;
  label: string;
  group: string;
  min: number;
  max: number;
  step: number;
  help: string;
  integer: boolean;
  initial: boolean;
  hot: boolean;
};
type Schema = { defaults: Config; fields: Field[]; training_version: string };
type Snapshot = {
  run: string | null;
  state: string;
  message: string;
  revision: number;
  session: string;
  config: Config;
  stats: Record<string, any>;
  running: boolean;
  checkpoint: boolean;
  history: Point[];
  history_start?: number;
  sequence: number;
  logs: string[];
  runs: { name: string; updated: number }[];
  cpu_count: number;
  memory_gib: number;
  evaluation?: EvaluationStatus | null;
  history_evaluation?: EvaluationStatus | null;
};

const historyLimit = 17280;
function pendingEdits(edits: Edits, config: Config) {
  return Object.fromEntries(
    Object.entries(edits).filter(
      ([key, item]) => item && Object.hasOwn(config, key) && item.value !== config[key],
    ),
  );
}

const names: Record<string, string> = {
  idle: '待开始',
  starting: '正在启动',
  running: '训练中',
  stopping: '保存中',
  updating: '应用参数中',
  restarting: '应用参数中',
  recovering: '自动恢复中',
  saved: '已保存',
  error: '运行异常',
};
const loss: Series[] = [
  { key: 'policy', label: '策略', color: 'var(--teal)' },
  { key: 'value', label: '价值', color: 'var(--ember)' },
  { key: 'aux', label: '辅助', color: 'var(--gold)' },
];
const throughput: Series[] = [
  { key: 'cps', label: '命令', color: 'var(--teal)' },
  { key: 'sps', label: '训练样本', color: 'var(--ember)' },
];
const utilization: Series[] = [
  { key: 'cpu', label: '训练 CPU', color: 'var(--teal)' },
  { key: 'gpu', label: '整卡 GPU', color: 'var(--ember)' },
];
const memory: Series[] = [
  { key: 'ram', label: 'RAM', color: 'var(--teal)' },
  { key: 'vram', label: '显存', color: 'var(--ember)' },
  { key: 'replay', label: '回放', color: 'var(--gold)' },
];
const memoryWithCommit: Series[] = [
  ...memory,
  { key: 'private', label: '私有提交', color: 'var(--ink)' },
];
const freshName = () =>
  `训练-${new Date().toLocaleString('sv-SE').replace(/[-: ]/g, '').slice(0, 14)}`;

async function api(path: string, body?: unknown) {
  const response = await fetch(path, {
    ...(body
      ? {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-Haojie-Control': '1',
          },
          body: JSON.stringify(body),
        }
      : {}),
    signal: AbortSignal.timeout(10000),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || '服务请求失败');
  return data;
}

export default function App() {
  const [schema, setSchema] = useState<Schema>();
  const [state, setState] = useState<Snapshot>();
  const [points, setPoints] = useState<Point[]>([]);
  const [edits, setEdits] = useState<Edits>({});
  const [creating, setCreating] = useState(true);
  const [name, setName] = useState(freshName);
  const [busy, setBusy] = useState(false);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState('');
  const [range, setRange] = useState(3600);
  const [smoothing, setSmoothing] = useState(60);
  const [raw, setRaw] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [sharedCursor, setSharedCursor] = useState<{
    chart: string;
    value: number;
  } | null>(null);
  const latest = useRef<Snapshot | undefined>(undefined);
  const initialized = useRef(false);
  const drawerToggleRef = useRef<HTMLButtonElement>(null);

  const accept = (data: Snapshot, defaults = schema?.defaults) => {
    const previous = latest.current;
    if (
      previous?.session === data.session &&
      (data.revision < previous.revision ||
        (data.revision === previous.revision && data.sequence < previous.sequence))
    )
      return false;
    const sameRun = previous?.session === data.session && previous.run === data.run;
    if (sameRun && !('evaluation' in data)) {
      data.evaluation = previous.evaluation;
      data.history_evaluation = previous.history_evaluation;
    }
    latest.current = data;
    if (previous && (!sameRun || (!previous.running && data.running))) {
      setCreating(!data.run);
      setEdits({});
      setError('');
      setSharedCursor(null);
      setName(freshName());
      setDrawerOpen(!data.running);
    } else if (data.running && data.revision !== previous?.revision) {
      // 只丢弃已由训练确认的值，其他字段继续跟随当前服务配置。
      setCreating(false);
      setEdits((old) => pendingEdits(old, data.config));
    }
    setState(data);
    if (!sameRun) {
      setPoints(data.history.slice(-historyLimit));
    } else {
      const added = data.history.filter((p) => p.id > previous.sequence);
      // 重选同名目录也会清空服务端历史。沿用递增序号，按服务端窗口撤下旧点。
      if (added.length || data.history_start !== previous.history_start) {
        const start = data.history_start ?? 0;
        setPoints((old) => [...old.filter((p) => p.id >= start), ...added].slice(-historyLimit));
      }
    }
    setConnected(true);
    if (!initialized.current) {
      initialized.current = true;
      setCreating(!data.run);
      // 正在训练时默认收起参数抽屉，让一屏完整呈现监控与评测；未启动时展开以便配置。
      setDrawerOpen(!data.running);
      let saved: {
        run?: string;
        session?: string;
        edits?: Edits;
        creating?: boolean;
        name?: string;
      } = {};
      try {
        saved = JSON.parse(sessionStorage.getItem('haojie-training-v9-draft') || '{}');
      } catch {
        /* 损坏草稿不影响服务端训练。 */
      }
      if (
        saved?.session === data.session &&
        saved.run === (data.run || '') &&
        !(saved.creating && data.running)
      ) {
        if (saved.edits) {
          const base = saved.creating && defaults ? defaults : data.config;
          setEdits(pendingEdits(saved.edits, base));
        }
        if (saved.creating != null) setCreating(saved.creating);
        if (saved.name) setName(saved.name);
      }
    }
    return true;
  };

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const previous = latest.current;
        let [data, definitions] = await Promise.all([
          api(`/api/state?since=${previous?.sequence || 0}`),
          schema ? Promise.resolve(null) : api('/api/schema'),
        ]);
        if (!cancelled && previous && data.session !== previous.session) {
          // 服务重启后旧序号与旧默认配置均失效。收到新窗口和配置后再允许操作。
          setConnected(false);
          [data, definitions] = await Promise.all([api('/api/state?since=0'), api('/api/schema')]);
        }
        if (!cancelled) {
          const accepted = accept(data, definitions?.defaults);
          if (accepted && definitions) setSchema(definitions);
        }
      } catch {
        if (!cancelled) setConnected(false);
      }
      if (!cancelled) timer = setTimeout(poll, 2000);
    };
    void poll();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [!!schema]);

  useEffect(() => {
    if (initialized.current) {
      try {
        sessionStorage.setItem(
          'haojie-training-v9-draft',
          JSON.stringify({ run: state?.run || '', session: state?.session, edits, creating, name }),
        );
      } catch {
        /* 页面存储不可用时仍可操作服务。 */
      }
    }
  }, [edits, creating, name, state?.run, state?.session]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && state?.running) {
        setDrawerOpen(false);
        drawerToggleRef.current?.focus();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawerOpen, state?.running]);

  const recovering = state?.state === 'recovering';
  const pending =
    busy || ['starting', 'stopping', 'restarting', 'updating'].includes(state?.state || '');
  const baseline = (creating ? schema?.defaults : state?.config) ?? {};
  const edit = (key: string, value: number | string) => {
    setEdits((old) => {
      const next = { ...old };
      if (baseline[key] === value) delete next[key];
      else next[key] = { base: baseline[key], value };
      return next;
    });
  };
  const changedKeys = Object.keys(edits).filter((k) => edits[k].value !== baseline[k]);
  const changes = Object.fromEntries(changedKeys.map((k) => [k, edits[k].value]));
  const draft: Config = { ...baseline, ...changes };
  const conflict = changedKeys.find((k) => edits[k].base !== baseline[k]);
  const warning = conflict
    ? `${schema?.fields.find((f) => f.key === conflict)?.label ?? conflict}已在其他页面或恢复时变更，请重新填写或撤销修改。`
    : error;
  const changed = changedKeys.length > 0;
  const hotFields = schema?.fields.filter((f) => f.hot) || [];
  const onlyHotChanged = changed && changedKeys.every((k) => hotFields.some((f) => f.key === k));

  const act = async (action: string, selected?: string) => {
    if (!connected || pending || !state) return;
    setError('');
    if (['start', 'resume', 'apply'].includes(action) && schema) {
      if (conflict) return;
      const invalid = schema.fields.find(
        (f) =>
          typeof draft[f.key] !== 'number' ||
          !Number.isFinite(Number(draft[f.key])) ||
          Number(draft[f.key]) < f.min ||
          Number(draft[f.key]) > f.max ||
          (f.integer && !Number.isInteger(Number(draft[f.key]))),
      );
      if (invalid) {
        setDrawerOpen(true);
        setError(
          `${invalid.label}须在 ${invalid.min}–${invalid.max} 之间${invalid.integer ? '且为整数' : ''}`,
        );
        requestAnimationFrame(() => document.getElementById(invalid.key)?.focus());
        return;
      }
    }
    setBusy(true);
    try {
      const data = await api('/api/control', {
        action,
        name: selected || name,
        config:
          action === 'start'
            ? draft
            : action === 'apply' || action === 'resume'
              ? changes
              : undefined,
        revision: state?.revision,
        session: state?.session,
        since: state?.sequence,
      });
      // 旧服务的回执不能覆盖重连后的新页面或清空新草稿。
      if (latest.current?.session !== state.session || !accept(data)) return;
      if (action === 'stop') {
        setDrawerOpen(true);
      } else {
        if (action !== 'apply') setEdits({});
        setCreating(false);
        if (action === 'start' || action === 'resume') setDrawerOpen(false);
      }
    } catch (e) {
      if (latest.current?.session !== state.session) return;
      const message = e instanceof Error ? e.message : '操作失败，请重试';
      setError(message);
      const field = schema?.fields.find((f) => message.startsWith(f.label));
      if (field) {
        setDrawerOpen(true);
        requestAnimationFrame(() => document.getElementById(field.key)?.focus());
      }
    } finally {
      setBusy(false);
    }
  };

  // 新建仅是本页草稿。控制请求仍要携带服务端修订号，监控区则不展示上一个目录。
  const observed = creating ? undefined : state;
  const recent = creating ? undefined : points.at(-1);
  const activePoints = useMemo(() => {
    if (creating) return [];
    const start = (recent?.t ?? 0) - range;
    return points.filter((p) => p.t >= start);
  }, [creating, points, recent, range]);
  const resourceSeries = useMemo(
    () =>
      activePoints.some((p) => typeof p.vram_busy === 'number')
        ? [...utilization, memoryActivity]
        : utilization,
    [activePoints],
  );
  const stat = observed?.stats || {};
  const commitFree =
    typeof recent?.commit_free === 'number'
      ? recent.commit_free
      : stat.memory?.commit_free != null
        ? stat.memory.commit_free / 1024 ** 3
        : null;
  const compute = stat.compute;
  const cursorTime =
    sharedCursor && recent && activePoints.length
      ? activePoints[0].t + sharedCursor.value * Math.max(1, recent.t - activePoints[0].t)
      : null;
  const load = cursorTime == null ? stat.device_load : readSample(activePoints, cursorTime);
  const shares: number[] = compute?.shares ?? [];
  const hasCosts = shares.some((f) => f > 0);
  const curriculum = !creating && stat.curriculum;
  const allGroups = [...new Set(schema?.fields.map((f) => f.group))];
  const chartProps = (chartId: string) => ({
    points: activePoints,
    seconds: smoothing,
    raw,
    cursor: sharedCursor?.value ?? null,
    showTooltip: sharedCursor?.chart === chartId,
    onCursorChange: (value: number | null) =>
      setSharedCursor(value == null ? null : { chart: chartId, value }),
  });

  const renderField = (f: Field) => (
    <label className="field" key={f.key} htmlFor={f.key}>
      <span className="field-label">
        {f.label}
        {f.hot && <em className="hot-tag">热调</em>}
      </span>
      {f.key === 'warmup' ? (
        <select
          id={f.key}
          value={draft[f.key] ?? 1}
          disabled={pending || !creating}
          aria-describedby={`${f.key}-help`}
          onChange={(e) => edit(f.key, Number(e.target.value))}
        >
          <option value={1}>开启</option>
          <option value={0}>关闭</option>
        </select>
      ) : (
        <input
          id={f.key}
          type="number"
          min={f.min}
          max={f.max}
          step={f.step}
          value={draft[f.key] ?? ''}
          disabled={pending || (!creating && f.initial)}
          aria-describedby={`${f.key}-help`}
          aria-invalid={error.startsWith(f.label) || undefined}
          onChange={(e) => edit(f.key, e.target.value === '' ? '' : Number(e.target.value))}
        />
      )}
      <small id={`${f.key}-help`}>{f.help}</small>
    </label>
  );

  const targetGames = Number(draft.workers || 0) * Number(draft.games_per_worker || 0);
  const applyLabel = !changed ? '应用参数' : onlyHotChanged ? '在线热应用' : '保存并重启应用';

  return (
    <div className="console-shell">
      <header className="topbar">
        <a href="/" className="brand" aria-label="浩劫训练台首页">
          <span className="brand-mark" aria-hidden="true">
            劫
          </span>
          <span>
            浩劫<small>训练台</small>
          </span>
        </a>
        <div className="run-selector">
          <label htmlFor="run-select">当前训练</label>
          <select
            id="run-select"
            value={creating ? '' : state?.run || ''}
            disabled={!connected || pending || state?.running}
            onChange={(e) => {
              if (changed) {
                setError('有未应用的参数修改，请先应用或撤销修改再切换训练。');
                return;
              }
              if (!e.target.value) {
                setCreating(true);
                setEdits({});
                setError('');
                setSharedCursor(null);
                setName(freshName());
                setDrawerOpen(true);
              } else void act('select', e.target.value);
            }}
          >
            <option value="">新建训练</option>
            {state?.runs.map((r) => (
              <option key={r.name} value={r.name}>
                {r.name}
              </option>
            ))}
          </select>
        </div>
        <div className="stage-track" aria-label="训练方式">
          <span>
            纯自对弈 · {schema?.training_version || '—'} ·{' '}
            {!creating && stat.parameters
              ? `${(stat.parameters / 1e6).toFixed(2)}M`
              : `${draft.width}×${draft.layers}×${draft.heads}`}{' '}
            · BF16
          </span>
          <small>
            {state?.cpu_count || '—'} 核 / {state?.memory_gib || '—'} GiB
          </small>
        </div>
        <span className={`state-pill ${observed?.state || 'idle'}`}>
          <i />
          {connected ? names[observed?.state || 'idle'] : state ? '连接中断' : '正在连接'}
        </span>
        <div className="main-actions">
          <button
            ref={drawerToggleRef}
            className={`button ghost drawer-toggle ${drawerOpen ? 'active' : ''}`}
            type="button"
            aria-expanded={drawerOpen}
            aria-controls="parameters-drawer"
            onClick={() => setDrawerOpen((v) => !v)}
          >
            参数配置
            <span className="toggle-meta">{targetGames || '—'} 局</span>
            {changed && <i className="dirty-dot" aria-label="存在未应用修改" />}
          </button>
          {state?.running ? (
            <button
              className="button outline"
              type="button"
              disabled={!connected || pending}
              onClick={() => void act('stop')}
            >
              <span aria-hidden="true">Ⅱ</span> {recovering ? '取消自动恢复' : '保存并停止'}
            </button>
          ) : (
            <button
              className="button primary"
              form="parameters"
              type="submit"
              disabled={
                !connected || pending || !schema || !!conflict || (!creating && !state?.checkpoint)
              }
            >
              <span aria-hidden="true">▶</span> {creating ? '开始训练' : '继续训练'}
            </button>
          )}
        </div>
      </header>

      <div className="status-strip">
        <div
          className={`feedback ${warning || (!connected && state) ? 'failure' : ''}`}
          role={warning ? 'alert' : 'status'}
          aria-live="polite"
        >
          {warning ||
            (!connected && state
              ? '暂时无法连接控制服务。保留当前读数，恢复连接后可继续操作。'
              : creating && state?.run
                ? '正在配置新训练，开始后将使用独立目录。'
                : state?.message || '正在连接本地训练服务…')}
        </div>
        {curriculum && (
          <span className="curriculum-note" aria-label="训练阶段">
            {curriculum.phase === 'warmup'
              ? `冷启动 · ${curriculum.simulations} 模拟${curriculum.step_limit && curriculum.step_limit < 96 ? ` / ${curriculum.step_limit} 步` : ''} · ${curriculum.finished_games}/${curriculum.target_games} 终局 · ${curriculum.value_samples}/${curriculum.target_value_samples} 真值位置`
              : `正式 · ${curriculum.simulations} 模拟 · 深 ${number(stat.deep_commands, 0)} / 局部 ${number(stat.local_commands, 0)} / 快 ${number(stat.fast_commands, 0)} · 深搜 ${number(100 * curriculum.deep_fraction, 2)}%–${number(100 * curriculum.critical_deep_fraction, 2)}%`}
          </span>
        )}
        <span className="lifecycle-note">
          {number(stat.active_games, 0)} 局在途 · {number(stat.queued_games, 0)} 局待恢复 ·
          刷新或关闭页面不停止训练
        </span>
      </div>

      <section className="metrics" aria-label="核心运行指标">
        <Metric
          label="累计更新"
          value={number(stat.updates, 0)}
          unit="次"
          hint={`${number(stat.trained_samples, 0)} 样本已消费`}
        />
        <Metric
          label="自然终局"
          value={number(stat.completed, 0)}
          unit="局"
          hint={`开局 ${number(stat.full_completed, 0)} · 分叉 ${number(stat.endgame_completed, 0)} · 截断 ${number(stat.truncated, 0)}`}
        />
        <Metric
          label="命令吞吐"
          value={number(recent?.cps as number)}
          unit="/ 秒"
          hint="相邻快照计数差"
        />
        <Metric
          label="样本吞吐"
          value={number(recent?.sps as number)}
          unit="/ 秒"
          hint={
            compute?.supervised_fraction == null
              ? '实际训练消费速度'
              : `本次有效 ${number(compute.supervised_per_second, 1)}/秒 · ${number(compute.supervised_fraction * 100, 1)}%`
          }
        />
        <Metric
          label="GPU / 显存"
          value={recent?.gpu != null ? `${number(recent.gpu as number, 0)}%` : '—'}
          unit={recent?.vram != null ? `${number(recent.vram as number, 2)} GiB` : ''}
          hint={
            `CPU ${number(recent?.cpu as number, 0)}% · RAM ${number(recent?.ram as number, 2)} GiB` +
            (recent?.gpu_watts != null ? ` · GPU ${number(recent.gpu_watts as number, 0)} W` : '')
          }
        />
      </section>

      <section className="search-costs" aria-label="搜索算力与产出">
        <span>
          编码 / 命令 <b>{number(compute?.encodes_per_command)}</b>
        </span>
        <span className="share" title="最近 1024 个正式根，按实际前向形状估算">
          算力估算
          {hasCosts ? (
            (['快', '局部', '深'] as const).map((name, i) => (
              <b key={name}>
                {name} {number(100 * shares[i], 1)}%
              </b>
            ))
          ) : (
            <b>等待正式根</b>
          )}
        </span>
        <span title="至少一次抵达完整视野的深搜根">
          完整深搜 / 分 <b>{number(compute?.deep_per_minute, 1)}</b>
        </span>
        {compute?.opening_positions != null && (
          <span
            title={`本次启动以来，标准开局前 10 个单方回合有模拟的深搜根 / 有预测的学习根。开局普通根当前抽签概率 ${number(100 * curriculum?.opening_deep_fraction, 2)}%`}
          >
            开局深搜{' '}
            <b>
              {number(compute.opening_deep, 0)} / {number(compute.opening_positions, 0)}
            </b>
          </span>
        )}
        {compute?.deployment_comparisons != null && (
          <span title="本次启动以来同牌同模式的实测落点比较组数，按生成的训练标签统计">
            落点对照 <b>{number(compute.deployment_comparisons, 0)}</b>
          </span>
        )}
        <span
          title={`本次启动以来，普通策略目标相对冻结先验的平均 KL ${number(compute?.policy_kl, 5)} · 总变差 ${number(compute?.policy_tv, 5)} · 搜索监督权重 ${number(compute?.policy_quality, 3)}`}
        >
          策略位置 / 分 <b>{number(compute?.policy_per_minute, 1)}</b>
        </span>
        <span title="不含人工课程和截断">
          自然终局 / 时 <b>{number(compute?.natural_per_hour, 1)}</b>
        </span>
      </section>

      <div className="cockpit">
        <main className="charts-pane">
          <div className="chart-controls">
            <h2>
              训练趋势 <small>四图联动读数 · 最多 24 小时</small>
            </h2>
            <div>
              <label>
                范围
                <select
                  aria-label="图表时间范围"
                  value={range}
                  onChange={(e) => setRange(+e.target.value)}
                >
                  <option value={600}>10 分钟</option>
                  <option value={3600}>1 小时</option>
                  <option value={21600}>6 小时</option>
                  <option value={86400}>24 小时</option>
                </select>
              </label>
              <label>
                平滑
                <select
                  aria-label="曲线平滑时长"
                  value={smoothing}
                  onChange={(e) => setSmoothing(+e.target.value)}
                >
                  {[15, 30, 60, 120].map((n) => (
                    <option key={n} value={n}>
                      {n} 秒
                    </option>
                  ))}
                </select>
              </label>
              <label className="check-label">
                <input type="checkbox" checked={raw} onChange={(e) => setRaw(e.target.checked)} />
                原始线
              </label>
            </div>
          </div>
          <div className="charts">
            <Chart title="学习损失" subtitle="EMA" series={loss} {...chartProps('loss')} />
            <Chart
              title="采集与学习"
              subtitle="决策 / 消费"
              unit="每秒"
              series={throughput}
              {...chartProps('throughput')}
            />
            <Chart
              title="计算资源"
              subtitle="CPU / 整卡 GPU"
              unit="%"
              ceiling={100}
              series={resourceSeries}
              {...chartProps('utilization')}
            />
            <Chart
              title="内存与显存"
              subtitle={
                commitFree != null
                  ? `系统可提交余量 ${number(commitFree, 2)} GiB`
                  : 'RAM / 显存 / 回放'
              }
              unit="GiB"
              series={
                recent?.private != null || stat.memory?.private != null ? memoryWithCommit : memory
              }
              {...chartProps('memory')}
            />
          </div>
        </main>

        <section className="overview-pane" aria-label="回放、价值监控、评测与运行记录">
          {stat.device_load && <DeviceLoad sample={load} cursorTime={cursorTime} />}
          {stat.runtime_profile && <RuntimeProfile data={stat.runtime_profile} points={points} />}
          {stat.replay_sources && (
            <section className="evaluation replay-card" aria-labelledby="replay-heading">
              <div className="evaluation-heading">
                <h2 id="replay-heading">回放贡献</h2>
                <span className="eval-meta">
                  课程 {number(stat.course_active || 0, 0)} 局在途 ·{' '}
                  {number(stat.course_completed || 0, 0)} 局完成
                </span>
              </div>
              <div className="evaluation-table">
                <table>
                  <thead>
                    <tr>
                      <th>来源</th>
                      <th>棋局</th>
                      <th>位置</th>
                      <th>抽样次数</th>
                      <th>累计价值权重</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries({
                      terminal: '真终局',
                      truncated: '截断局',
                      running: '在途局',
                      course: '人工课程',
                    }).map(([key, label]) => {
                      const source = stat.replay_sources[key];
                      if (!source) return null;
                      return (
                        <tr key={key}>
                          <th scope="row">{label}</th>
                          <td>{number(source.games, 0)}</td>
                          <td>{number(source.positions, 0)}</td>
                          <td>{number(source.draws, 0)}</td>
                          <td>{number(source.value_weight, 2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
          {stat.learning && <LearningDiagnostics data={stat.learning} />}
          {stat.learning_error && (
            <p className="eval-error" role="alert">
              学习日志写入失败，{stat.learning_error}
            </p>
          )}
          {stat.value_monitor && <ValueMonitor data={stat.value_monitor} compute={compute} />}
          <Evaluation
            status={observed?.evaluation}
            nextSeconds={observed?.state === 'running' ? stat.device_load?.eval_next_seconds : null}
            interval={Number(baseline.evaluation_seconds ?? 14400)}
          />
          <Evaluation
            kind="history"
            status={observed?.history_evaluation}
            games={Number(baseline.history_evaluation_games ?? 0)}
            interval={0}
          />
          <details className="run-log">
            <summary>
              运行记录 <span>{observed?.logs.length || 0} 条</span>
            </summary>
            <pre>{observed?.logs.join('\n') || '暂无异常或额外运行消息。'}</pre>
          </details>
        </section>

        <aside
          id="parameters-drawer"
          className={`parameters ${drawerOpen ? 'open' : 'closed'}`}
          aria-label="训练参数"
          hidden={!drawerOpen}
        >
          <div className="parameter-title">
            <div>
              <h2>训练参数</h2>
              <span>{state?.running ? '运行中调参' : creating ? '新建启动配置' : '续训配置'}</span>
            </div>
            <button
              className="button ghost close-drawer"
              type="button"
              onClick={() => {
                setDrawerOpen(false);
                drawerToggleRef.current?.focus();
              }}
            >
              收起
            </button>
          </div>
          <div className="concurrency">
            <span>并行对局</span>
            <strong>
              {targetGames}
              <small>目标</small>
            </strong>
            <p>
              {number(stat.active_games, 0)} 局在途 · {number(stat.queued_games, 0)} 局待恢复
            </p>
            <div>
              {draft.workers || '—'} 线程 <b>×</b> {draft.games_per_worker || '—'} 局 / 线程
            </div>
          </div>
          <form
            id="parameters"
            noValidate
            onSubmit={(e) => {
              e.preventDefault();
              if (recovering) return;
              void act(state?.running ? 'apply' : creating ? 'start' : 'resume');
            }}
          >
            {creating && (
              <label className="field new-name">
                训练名称
                <input
                  id="run-name"
                  value={name}
                  disabled={pending}
                  maxLength={64}
                  onChange={(e) => setName(e.target.value)}
                  autoComplete="off"
                />
                <small>新建独立目录，保存点不会覆盖其他训练。</small>
              </label>
            )}
            {creating && (
              <label className="field">
                训练设备
                <select
                  id="device"
                  value={draft.device ?? 'cuda'}
                  disabled={pending}
                  onChange={(e) => edit('device', e.target.value)}
                >
                  <option value="cuda">CUDA</option>
                  <option value="cpu">CPU</option>
                </select>
              </label>
            )}
            {state?.running && hotFields.length > 0 && (
              <details open className="parameter-group hot-group">
                <summary>
                  在线热调 <small>不停训生效</small>
                  <span aria-hidden="true">＋</span>
                </summary>
                <div className="fields">{hotFields.map(renderField)}</div>
              </details>
            )}
            {allGroups.map((group, index) => {
              const items = (schema?.fields || []).filter(
                (f) => f.group === group && (!state?.running || !f.hot),
              );
              if (!items.length) return null;
              return (
                <details key={group} open={index === 0} className="parameter-group">
                  <summary>
                    {group}
                    <span aria-hidden="true">＋</span>
                  </summary>
                  <div className="fields">{items.map(renderField)}</div>
                </details>
              );
            })}
            <div className="parameter-footer">
              <p>
                {state?.running
                  ? changed
                    ? onlyHotChanged
                      ? '本次仅修改热调项，点击后直接在线生效，不中断训练和回放。'
                      : '本次包含并发/搜索等冷参数，点击后将先保存恢复点再重启续训。'
                    : '标有“热调”的参数在线生效；其余参数应用时会保存并重启。'
                  : '配置与命令行引擎共用校验；主干 BF16，学习器 FP32 主权重。'}
              </p>
              {state?.running && (
                <button
                  className="button primary"
                  type="submit"
                  disabled={!connected || pending || recovering || !changed || !!conflict}
                >
                  {applyLabel}
                </button>
              )}
              <button
                className="button ghost"
                type="button"
                disabled={pending || !schema || !changed}
                onClick={() => {
                  setEdits({});
                  setError('');
                }}
              >
                撤销未应用修改
              </button>
            </div>
          </form>
        </aside>
      </div>
    </div>
  );
}

function Metric({
  label,
  value,
  unit,
  hint,
}: {
  label: string;
  value: string;
  unit: string;
  hint: string;
}) {
  return (
    <div className="metric">
      <span>{label}</span>
      <div>
        <strong>{value}</strong>
        {unit && <small>{unit}</small>}
      </div>
      <p>{hint}</p>
    </div>
  );
}
