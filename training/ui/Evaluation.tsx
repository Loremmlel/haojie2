type Game = {
  difficulty: string;
  pair: number;
  seed: number;
  learner: number;
  winner?: number | 'draw' | 'unknown' | null;
  truncation?: string | null;
  steps?: number;
  error?: string;
};
type Score = {
  pairs: number;
  wins: number;
  losses: number;
  draws: number;
  unknown: number;
  errors: number;
  win_rate?: number | null;
  score_rate?: number | null;
  score_interval?: [number, number];
  verdict?: string;
};
export type EvaluationStatus = {
  state: string;
  version?: number;
  search_version?: string;
  started_at: number;
  completed?: number;
  total?: number;
  current?: Game | null;
  progress?: {
    active: (Omit<Game, 'seed'> & { ply: number })[];
    elapsed: number;
    commands: number;
    batches: number;
    encodes: number;
    budget_wait: number;
    queue_wait: number;
    owner_seconds: number | null;
    graphs?: { reuse_rate: number; eviction: number } | null;
  };
  results?: Game[];
  summary?: Record<string, Score>;
  error?: string;
  opponents?: number[];
  games?: number;
  simulations?: number;
  depth?: number;
  value_temperature?: number;
  pending?: number;
};
const difficulty: Record<string, string> = { easy: '简单', medium: '普通', hard: '困难' };
const states: Record<string, string> = {
  queued: '等待测评',
  starting: '正在启动',
  running: '对弈中',
  stopped: '随训练停止',
  completed: '本轮结束',
  failed: '评测异常',
};
const verdicts: Record<string, string> = {
  ahead: '本轮领先',
  behind: '本轮落后',
  uncertain: '差异未明',
  incomplete: '样本未齐',
};
const percent = (value?: number | null) => (value == null ? '—' : `${(value * 100).toFixed(1)}%`);
const outcome = (game: Game) =>
  game.error
    ? '失败'
    : game.truncation != null || ![1, 2, 'draw'].includes(game.winner ?? '')
      ? '未知'
      : game.winner === 'draw'
        ? '平'
        : game.winner === game.learner
          ? '胜'
          : '负';

export function Evaluation({
  status,
  interval,
  nextSeconds,
  kind = 'manual',
  games = 0,
}: {
  status?: EvaluationStatus | null;
  interval: number;
  nextSeconds?: number | null;
  kind?: 'manual' | 'history';
  games?: number;
}) {
  const history = kind === 'history';
  // 早期进度记录缺少计时或明细时仍展示本轮结果和当前对局。
  const p = status?.progress;
  const progress =
    p && Array.isArray(p.active) && Number.isFinite(p.budget_wait) && Number.isFinite(p.queue_wait)
      ? p
      : undefined;
  const active = status?.state === 'running' && progress?.active.length;
  const id = `${kind}-evaluation-title`;
  const opponents = history
    ? Object.fromEntries(
        (status?.opponents ?? []).map((v, i, values) => [
          String(v),
          `v${v} · ${i === 0 ? (values.length === 1 ? '基线 / 上一版' : '基线') : '上一版'}`,
        ]),
      )
    : difficulty;
  const label = (key: string) => opponents[key] ?? `v${key}`;
  const stateLabel = status
    ? states[status.state] || status.state
    : (history ? games : interval)
      ? '等待首轮'
      : '已关闭';

  return (
    <section className="evaluation" aria-labelledby={id}>
      <div className="evaluation-heading">
        <div>
          <h2 id={id}>{history ? '历史模型对弈' : '手工 AI 对弈'}</h2>
          <span className="eval-meta">
            {status ? (
              <>
                搜索 {status.search_version ?? 'v9'} · v{status.version ?? '—'} ·{' '}
                {status.completed ?? 0} / {status.total ?? (history ? 0 : 12)} 局
                {(history || status.simulations != null) && (
                  <>
                    {' '}
                    · MCTS {status.simulations ?? '—'}/深{status.depth ?? '—'}
                  </>
                )}
                {status.value_temperature != null && <> · 叶估值温度 {status.value_temperature}</>}
                {history && <> · 排队 {status.pending ?? 0} 轮</>}
              </>
            ) : history ? (
              games ? (
                `归档后对比基线与上一版 · 各 ${games} 局`
              ) : (
                '历史对弈已关闭'
              )
            ) : interval ? (
              `每 ${Number((interval / 60).toFixed(2))} 分钟一轮 · 三档各 4 局`
            ) : (
              '定时评测已关闭'
            )}
            {nextSeconds != null && !['running', 'queued'].includes(status?.state ?? '') && (
              <> · 下轮约 {Math.ceil(nextSeconds / 60)} 分钟后</>
            )}
          </span>
        </div>
        <span className={`eval-badge ${status?.state || 'idle'}`}>{stateLabel}</span>
      </div>

      {status ? (
        <>
          {progress && (
            <details className="evaluation-progress">
              <summary>
                {active ? '在弈 ' + active + ' 局 · ' : ''}用时 {Math.floor(progress.elapsed)} 秒 ·
                编码 {progress.encodes} 次 · {progress.commands} 步
              </summary>
              <div>
                {progress.batches} 批 · 预算等待 {progress.budget_wait.toFixed(1)} 秒 · 排队{' '}
                {progress.queue_wait.toFixed(1)} 秒
                {progress.owner_seconds != null && (
                  <> · 设备服务 {progress.owner_seconds.toFixed(1)} 秒</>
                )}
                {progress.graphs && (
                  <>
                    {' '}
                    · 图复用 {percent(progress.graphs.reuse_rate)} · 淘汰 {progress.graphs.eviction}
                  </>
                )}
              </div>
              {!!active &&
                progress.active.map((game) => (
                  <div key={game.difficulty + '-' + game.pair + '-' + game.learner}>
                    {label(game.difficulty)} · 第 {game.pair + 1} 对 · 模型
                    {game.learner === 1 ? '先手' : '后手'} · {game.steps} 步 · 第 {game.ply} 回合
                  </div>
                ))}
            </details>
          )}
          {!progress && status.current && status.state === 'running' && (
            <p className="evaluation-progress" role="status">
              进行中：{label(status.current.difficulty)} · 第 {status.current.pair + 1} 对 · 模型
              {status.current.learner === 1 ? '先手' : '后手'} · {status.current.steps ?? 0} 步
            </p>
          )}
          {status.error && (
            <p className="eval-error" role="alert">
              {status.error}
            </p>
          )}
          <div
            className="evaluation-table"
            tabIndex={0}
            role="region"
            aria-label={history ? '本轮历史模型结果' : '本轮各难度结果'}
          >
            <table>
              <thead>
                <tr>
                  <th scope="col">{history ? '对手' : '难度'}</th>
                  <th scope="col">完整对</th>
                  <th scope="col">胜 / 负 / 平</th>
                  <th scope="col">未知 / 错</th>
                  {history && (
                    <>
                      <th scope="col">胜率 / 得分率</th>
                      <th scope="col">95% 区间</th>
                      <th scope="col">判断</th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody>
                {Object.entries(opponents).map(([key, rowLabel]) => {
                  const score = status.summary?.[key];
                  return (
                    <tr key={key}>
                      <th scope="row">{rowLabel}</th>
                      <td>
                        {score?.pairs ?? 0} / {history ? (status.games ?? games) / 2 : 2}
                      </td>
                      <td>
                        {score?.wins ?? 0} / {score?.losses ?? 0} / {score?.draws ?? 0}
                      </td>
                      <td>
                        {score?.unknown ?? 0} / {score?.errors ?? 0}
                      </td>
                      {history && (
                        <>
                          <td>
                            {percent(score?.win_rate)} / {percent(score?.score_rate)}
                          </td>
                          <td>
                            {score?.score_interval
                              ? score.score_interval.map(percent).join('–')
                              : '—'}
                          </td>
                          <td className={`verdict-${score?.verdict ?? 'incomplete'}`}>
                            {verdicts[score?.verdict ?? 'incomplete']}
                          </td>
                        </>
                      )}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="eval-foot">
            <span>
              冻结 {new Date(status.started_at * 1000).toLocaleTimeString('zh-CN')} ·
              仅统计完整镜像对{history ? '，平局计半分' : ''}
            </span>
            {!!status.results?.length && (
              <details className="evaluation-games">
                <summary>逐局记录与镜像种子 ({status.results.length})</summary>
                <ul>
                  {status.results.map((game) => (
                    <li key={`${game.difficulty}-${game.pair}-${game.learner}`}>
                      <strong>
                        {label(game.difficulty)} · 第 {game.pair + 1} 对 ·{' '}
                        {game.learner === 1 ? '先手' : '后手'}：{outcome(game)}
                      </strong>
                      <span>
                        种子 {game.seed} · {game.steps ?? '—'} 步{game.error && ` · ${game.error}`}
                      </span>
                    </li>
                  ))}
                </ul>
              </details>
            )}
          </div>
        </>
      ) : (
        <p className="eval-empty">
          {history
            ? games
              ? '首个训练后版本保存为基线，下一次历史归档后开始对比。停训时清空待评队列。'
              : '默认关闭后台自动历史对弈；需要时可在参数配置中设为正偶数开启，或离线独立评测。'
            : '每次开训重新计时，按间隔冻结权重并换边对弈。停训时保留已结束的棋局。'}
        </p>
      )}
    </section>
  );
}
