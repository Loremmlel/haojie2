import { useEffect, useRef, useState } from 'react';
import type { Command, Session } from '../../engine';
import { createGame, createSession, dispatch } from '../../engine';
import type { HaojieGameProps } from '../game/interaction/types';
import type { SaveStatus } from './storage';
import { readStoredSession, SAVE_LABELS, writeStoredSession } from './storage';
import { useGamePresentation } from './useGamePresentation';

export function randomSeed(): number {
  return typeof crypto !== 'undefined' && crypto.getRandomValues
    ? crypto.getRandomValues(new Uint32Array(1))[0] || 1
    : Date.now() >>> 0 || 1;
}
function boot(props: HaojieGameProps, key: string | null) {
  const fallback = () =>
    createSession(
      props.initialState ?? createGame(randomSeed(), props.initialMatch?.rules ?? 'classic'),
      props.initialMatch,
    );
  if (!key || typeof window === 'undefined')
    return { session: fallback(), notice: '', writable: true, restored: false, raw: null };
  try {
    const stored = readStoredSession(window.localStorage, key, fallback);
    // 宿主提供的开局仍优先显示；坏档保护也适用于有初始局面的实例。
    return props.initialState && stored.restored
      ? { ...stored, session: fallback(), notice: '', restored: false }
      : stored;
  } catch {
    return {
      raw: null,
      session: fallback(),
      notice: '浏览器禁止本机保存，请导出对局。',
      writable: false,
      restored: false,
    };
  }
}
/** 仅用于本地权威局面；受控入口不挂载此 Hook，也不启动其存档和 AI。 */
export function useGameSession(props: HaojieGameProps) {
  const { storageKey = null } = props;
  const [initial] = useState(() => boot(props, storageKey));
  const presentation = useGamePresentation(initial.notice);
  const { setNotice } = presentation;
  const [session, setSession] = useState(initial.session),
    live = useRef(session);
  const previous = useRef(initial.raw);
  const [status, setStatus] = useState<SaveStatus>(
    !storageKey ? 'disabled' : initial.writable ? 'saved' : 'blocked',
  );
  const writable = status !== 'blocked' && status !== 'conflict';
  const callback = useRef(props.onStateChange);
  callback.current = props.onStateChange;
  useEffect(() => {
    if (!storageKey || !writable) return;
    // 自动恢复时保留原文件，尤其是没有命令记录的旧 v2 悔棋快照。
    if (initial.restored && session === initial.session) return;
    let result: SaveStatus;
    try {
      result = writeStoredSession(window.localStorage, storageKey, session, previous);
    } catch {
      result = 'unavailable';
    }
    setStatus(result);
    if (result === 'conflict')
      setNotice(
        '存档已在别处更改或删除，本页暂停自动保存。可导出保留当前进度，新建或导入后恢复保存。',
      );
    if (result === 'snapshot') setNotice('空间有限，仅保存当前局面；完整历史请导出。');
    if (result === 'unavailable') setNotice('浏览器禁止本机保存，请用“导出存档”保存对局。');
  }, [initial, session, storageKey, writable]);
  useEffect(() => {
    callback.current?.(session.present);
  }, [session]);
  function replace(next: Session, explicit = false) {
    live.current = next;
    setSession(next);
    presentation.clear();
    if (explicit && storageKey) {
      // 仅明确新建或导入时接管当前存档，之后发生的变化仍受保护。
      try {
        previous.current = window.localStorage.getItem(storageKey);
        setStatus('saved');
      } catch {
        setStatus('blocked');
      }
    }
  }
  function execute(command: Command) {
    const next = dispatch(live.current, command);
    live.current = next;
    setSession(next);
    setNotice('');
    presentation.play(next.present.events);
    return next;
  }
  return { ...presentation, session, live, replace, execute, saveStatus: SAVE_LABELS[status] };
}
