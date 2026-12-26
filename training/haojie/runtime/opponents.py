"""在纯自对弈训练中按近期、归档间隔与实战成绩抽取对手。"""


class Opponents:
    def __init__(self, entries=None, *, reuse=1, window=None):
        self.entries = entries or []
        self.reuse = reuse
        # 近期组轮用两版，锚点和挑战组各一版。每个槽独立记录冻结版本和剩余次数。
        self.window = [[None, None], [None], [None]]
        if window is not None:
            versions = {entry["version"] for entry in self.entries}
            if not isinstance(window, list) or len(window) != len(self.window):
                raise ValueError("历史对手窗口分组无效")
            for group, slots in zip(window, self.window, strict=True):
                if not isinstance(group, list) or len(group) != len(slots):
                    raise ValueError("历史对手窗口槽数无效")
                for i, item in enumerate(group):
                    if item is None:
                        continue
                    if (not isinstance(item, tuple) or len(item) != 2
                            or not all(type(v) is int for v in item)
                            or item[0] not in versions or not 0 < item[1] < reuse):
                        raise ValueError("历史对手窗口版本或次数无效")
                    slots[i] = item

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
        # 复用时也按原域抽一次，保持建局随机流。只在槽轮换时采纳新版本。
        draw = choices[int(rng.integers(len(choices)))]["version"]
        if self.reuse == 1:
            return draw
        group = self.window[bucket]
        version, left = group.pop(0) or (draw, self.reuse)
        group.append((version, left - 1) if left > 1 else None)
        return version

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
