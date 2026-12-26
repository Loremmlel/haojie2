/** 对已经校验的规则数据按 JSON 值比较。忽略对象字段顺序，保留数组顺序，不作回放指纹。 */
export function ruleDataText(value: object): string {
  return JSON.stringify(value, (_key, item) =>
    item && typeof item === 'object' && !Array.isArray(item)
      ? Object.fromEntries(
          Object.keys(item)
            .sort()
            .map((key) => [key, item[key]]),
        )
      : item,
  );
}

