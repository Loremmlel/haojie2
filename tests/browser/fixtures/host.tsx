import { createRoot } from 'react-dom/client';
import { createDemoGame, HaojieGame } from '../../../src';
import type { GameState } from '../../../src';
declare global {
  interface Window {
    testStates: GameState[];
    renderHost: (storageKey?: string | null) => void;
  }
}
window.testStates = [];
// 专用测试宿主，生产入口不导入。
const root = createRoot(document.getElementById('root')!);
window.renderHost = (storageKey) =>
  root.render(
    <>
      <button id="host-button" style={{ borderRadius: 0 }}>
        宿主按钮
      </button>
      <HaojieGame
        initialState={storageKey === null ? createDemoGame() : undefined}
        storageKey={storageKey}
        onStateChange={(s) => {
          window.testStates[0] = s;
        }}
      />
      <HaojieGame
        initialState={createDemoGame()}
        storageKey={null}
        onStateChange={(s) => {
          window.testStates[1] = s;
        }}
      />
    </>,
  );
window.renderHost(null);
