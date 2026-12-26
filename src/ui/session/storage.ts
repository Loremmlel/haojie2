import type { Session } from '../../engine';
import { createSession, parseSession, serializeSession } from '../../engine';

/** 保留历史存储键，由解析器识别快照或增量格式，不因升级丢失旧局。 */
export const DEFAULT_STORAGE_KEY = 'haojie.session.v2';
export type StoragePort = Pick<Storage, 'getItem' | 'setItem'>;
export type SaveStatus = 'saved' | 'snapshot' | 'disabled' | 'blocked' | 'conflict' | 'unavailable';
export const SAVE_LABELS: Record<SaveStatus, string> = {
  saved: '对局已保存在此浏览器',
  snapshot: '已保存局面 · 历史请导出',
  disabled: '由宿主管理存档',
  blocked: '旧存档无法读取 · 自动保存已暂停',
  conflict: '存档已在别处更改 · 暂停保存，请导出',
  unavailable: '无法本机保存 · 请导出存档',
};
export function readStoredSession(storage: StoragePort, key: string, fallback: () => Session) {
  try {
    const raw = storage.getItem(key);
    if (raw !== null) {
      try {
        const session = parseSession(raw);
        return {
          raw,
          session,
          restored: true,
          notice:
            session.record?.origin === 'opening'
              ? '已恢复浩劫对局及开局以来的完整记录。'
              : '已恢复浩劫对局；记录从已知局面开始，不含此前过程。',
          writable: true,
        };
      } catch {
        return {
          raw,
          session: fallback(),
          restored: false,
          notice:
            '旧存档无法读取，已暂停自动保存以免覆盖。可导入有效存档，或明确新建一局后恢复保存。',
          writable: false,
        };
      }
    }
    const old = storage.getItem('haojie2.session.v1');
    return {
      raw,
      session: fallback(),
      restored: false,
      writable: true,
      notice: old ? '检测到1.x存档，旧存档保留不动，当前创建浩劫2.0新局。' : '',
    };
  } catch {
    return {
      raw: null,
      session: fallback(),
      restored: false,
      writable: false,
      notice: '浏览器无法读取本机存档，请使用导入和导出保存对局。',
    };
  }
}
export function writeStoredSession(
  storage: StoragePort,
  key: string,
  session: Session,
  previous: { current: string | null },
): SaveStatus {
  function write(next: Session, status: 'saved' | 'snapshot'): SaveStatus {
    const value = serializeSession(next);
    // localStorage 没有原子比较写入，只能拦截写前已经可见的变化。降级重试也要复读。
    let current: string | null;
    try {
      current = storage.getItem(key);
    } catch {
      return 'unavailable';
    }
    if (current !== value) {
      if (current !== previous.current) return 'conflict';
      storage.setItem(key, value);
    }
    previous.current = value;
    return status;
  }
  try {
    return write(session, 'saved');
  } catch {
    try {
      return write(createSession(session.present, session.match), 'snapshot');
    } catch {
      return 'unavailable';
    }
  }
}
