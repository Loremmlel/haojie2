# GitHub Pages与断点续局

## 从 main 根目录发布

仓库按 Pages 的 `Deploy from a branch → main → /(root)` 方式组织。根目录的 `index.html` 是完整离线游戏，`.nojekyll` 随页面保留。Pages 不会替项目运行 npm 脚本，单独生成 `dist/index.html` 只更新本地副本。

首次开发准备 rustup、平台链接器和 Node.js 22，再执行 `npm ci`。游戏源码改变后按[测试范围](maintenance/TESTING.md)验证，发布前可运行以下检查。

```sh
npm run deploy
npm test
```

`deploy` 在本地生成发行文件。根目录的 `index.html` 由 Windows 构建，与源码一起提交，合入远程 main 后触发发布。CI 和 Pages 各自运行。

两个 CI 平台都从源码构建 WASM，并用本机的 `dist/index.html` 运行离线游戏和 Worker 测试。Windows 的 `deploy:check` 对整页做逐字节比较，包含刚编译的 WASM。Linux 的 Rust 编译器可能生成不同的函数布局，内联字节也会影响 JS 压缩命名。遇到差异时，Linux 会校验发布内核的 WASM 格式，用它重新打包当前源码，再逐字节核对整页。Pages 子路径和续局测试直接使用根发行页。两个平台的检查都需要通过。

## 存档在浏览器，不在Pages服务器

游戏通过 `localStorage` 的 `haojie.session.v2` 键保存[增量存档](session/SAVES.md)，包含起点、已执行命令、当前局面和对局设置。运行时保留最近 60 步悔棋缓存。重做分支只在当前会话有效。

同一浏览器配置、同一origin、同一存储键、兼容的数据格式下，刷新、关闭标签、重开浏览器，以及GitHub Pages重新部署都通常可以继续。origin由协议、主机与端口确定，URL路径和Git提交SHA不参与。账号名相同的多个项目Pages页面可能共享origin，因此独立嵌入实例应使用不同storageKey。

会导致看不到原存档的主要情况是换浏览器/设备/配置、清除站点数据、隐私模式结束、存储被禁用或清理、协议/域名更换（包括启用自定义域名），或应用主动改存档schema/键名。这不是云同步。file://本地HTML的存储行为依浏览器而异，不承诺与HTTPS Pages或另一个本地路径共享；转移时导出再导入。

代码不会为了部署清空localStorage。损坏或不兼容的本机存档会暂停自动写入，避免启动新局后把原始数据悄悄覆盖；只有用户明确新建或导入有效存档后恢复写入。配额不足时尝试只保存当前局面，并提示导出完整历史；彻底写入失败会展示失败状态，不冒充“已保存”。

## 人机对局与旧档

AI Worker 和分片执行代码随页面内联。模式、难度和人类阵营保存在 `match` 中，刷新后 AI 从当前公开局面重新规划。旧 v2 存档缺少设置时按同屏双人恢复。旧版冲锋号令按抽取回合补齐 8 回合期限，对当前、过去与未来快照使用相同迁移。

## 官方参考

- [Pages入口文件](https://docs.github.com/en/pages/getting-started-with-github-pages/creating-a-github-pages-site)
- [配置发布来源及GITHUB_TOKEN注意事项](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
- [自定义Pages工作流](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages)
- [MDN localStorage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage)
