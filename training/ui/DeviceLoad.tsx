import { number, type Point } from './charts';

export function DeviceLoad({
  sample,
  cursorTime,
}: {
  sample?: Partial<Point>;
  cursorTime: number | null;
}) {
  const value = (key: string, digits = 0) => number(sample?.[key] as number, digits);
  const percent = (key: string) => number(100 * (sample?.[key] as number), 1) + '%';
  return (
    <section className="evaluation" aria-labelledby="device-heading">
      <div className="evaluation-heading">
        <h2 id="device-heading">推理与评测</h2>
        <span className="eval-meta">
          {cursorTime != null && <>{new Date(cursorTime * 1000).toLocaleTimeString('zh-CN')} · </>}
          {sample?.window_seconds != null ? <>近 {value('window_seconds')} 秒</> : '暂无采样'}
        </span>
      </div>
      {sample?.window_seconds != null && (
        <>
          <div className="value-metrics">
            <span title="在途历史对局数。多局可能共用一个权重版本。">
              历史对局 <b>{value('history_games_active')}</b>
            </span>
            <span title="含当前发布、待恢复和在途根引用的不同版本">
              活跃版本 <b>{value('active_versions')}</b>
            </span>
            <span title="设备上已绑定版本的槽数 / 冻结推理模型上限">
              驻留{' '}
              <b>
                {value('resident_versions')} / {value('cache_limit')}
              </b>
            </span>
            <span title="训练期间评测加载与推理占用设备执行线程的墙钟时间比例 / 设定上限">
              评测占比{' '}
              <b>
                {percent('eval_share')} / {percent('eval_limit')}
              </b>
            </span>
          </div>
          {sample.mean_batch != null && (
            <div
              className="eval-foot"
              title="平均批量按真实请求数计算。冻结小批包含历史对手和跨发布旧根中每批 1～3 条的请求。预取只统计同轮提前提交的第二条请求。"
            >
              平均批量 {value('mean_batch', 2)} · 冻结小批占比 {percent('small_frozen_share')} ·
              同轮预取 {value('paired_requests')} 次
            </div>
          )}
          <div
            className="eval-foot"
            title="换入耗时含未命中时的 CPU 准备、建槽和传输提交。建模只统计创建网络槽的时间。"
          >
            缓存未命中 {value('cache_misses')} / {value('cache_requests')} · 淘汰{' '}
            {value('cache_evictions')} · 换入 {value('cache_reload_ms', 1)} ms · 建模{' '}
            {value('model_builds')} 次 / {value('model_build_ms', 1)} ms
          </div>
        </>
      )}
    </section>
  );
}
