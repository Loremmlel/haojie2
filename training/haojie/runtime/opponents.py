"""在纯自对弈训练中按近期、归档间隔与实战成绩抽取对手。"""


class Opponents:
    ROTATION = 64

    def __init__(self, entries=None):
        self.entries = entries or []
        self._window = []
        self._window_left = 0

    def add(self, version, games):
        if not any(e["version"] == version for e in self.entries):
            self.entries.append(
                {"version": version, "games": games, "wins": 0, "matches": 0}
            )

    def choose(self, rng):
        if not self.entries:
            return None
        bucket = int(rng.choice(3, p=[0.4, 0.4, 0.2]))
        if bucket == 1:
            choices = self.anchors()
        elif bucket == 2:
            choices = self.challengers() or self.entries[-8:]
        else:
            choices = self.entries[-8:]
        return choices[int(rng.integers(len(choices)))]["version"]

    def window_state(self):
        if not self._window_left:
            return None
        return dict(versions=self._window.copy(), left=self._window_left)

    def restore_window(self, state, size):
        # 抽签使用窗口内下标。重排或重抽都会改变后续对手，重抽还会推进建局随机流。
        versions = state.get("versions") if isinstance(state, dict) else None
        left = state.get("left") if isinstance(state, dict) else None
        known = {entry["version"] for entry in self.entries}
        if (not isinstance(versions, list) or not 0 < len(versions) <= size
                or any(type(v) is not int or v not in known for v in versions)
                or len(set(versions)) != len(versions)
                or type(left) is not int or not 0 < left < self.ROTATION):
            raise ValueError("历史对手窗口的版本或剩余次数无效")
        self._window, self._window_left = versions.copy(), left

    def choose_windowed(self, rng, window, *, rotate_games=ROTATION):
        """按窗口集中激活少数历史版本，降低高并发下历史推理版本碎片化。"""
        if not self.entries:
            return None
        if window <= 0 or len(self.entries) <= window:
            return self.choose(rng)
        if not self._window or self._window_left <= 0:
            picked = []
            seen = set()
            # 沿用原 40/40/20 分布抽满一个活跃窗口；重复抽中时补采避免卡死。
            for _ in range(window * 4):
                version = self.choose(rng)
                if version not in seen:
                    seen.add(version)
                    picked.append(version)
                    if len(picked) == window:
                        break
            self._window = picked
            self._window_left = max(window, int(rotate_games))
        self._window_left -= 1
        return self._window[int(rng.integers(len(self._window)))]

    def anchors(self):
        # 不足一个历史窗口时沿用近期组；此后保留首版，其余位置随归档移动。
        latest = len(self.entries) - 1
        if latest < 8:
            return self.entries
        choices = [self.entries[0]]
        distance = 8
        while distance <= latest:
            # 到达 16、32、64… 期才加入前一段中点 12、24、48…，首版不重复占位。
            if distance > 8:
                choices.append(self.entries[latest - distance * 3 // 4])
            if distance < latest:
                choices.append(self.entries[latest - distance])
            distance *= 2
        return choices

    def challengers(self):
        # 至少八局才进入挑战组，等效十六局的对称先验抑制小样本波动。
        return sorted(
            (e for e in self.entries if e["matches"] >= 8),
            key=lambda e: (e["wins"] + 8) / (e["matches"] + 16),
            reverse=True,
        )[:8]

    def record(self, version, score):
        for entry in self.entries:
            if entry["version"] == version:
                entry["matches"] += 1
                entry["wins"] += score
