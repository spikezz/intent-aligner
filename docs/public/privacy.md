# 发布边界

Git 只发布源代码、通用文档、依赖清单、测试和经过审阅的合成示例。
本地会话配置 `sessions.yaml`、`corpus/`、`llm-home/`、`playground/`、实验脚本及原始 `docs/` 笔记不进入发布树。
公开文档放在 `docs/public/`。现有本地数据无需删除；取消跟踪用 `git rm --cached`。

`corpus/` 包含原始及合并会话、图片、提取结果和回放页面；`llm-home/` 包含模型请求和回答。
这些内容即使没有姓名或邮箱，也属于私人数据。公开示例必须重新编写，不能只替换姓名后复制真实对话。
唯一的例外是 `docs/public/pitch/` 下的讲义：它引用了作者本人在 demo 对话里的真实消息和语料统计，这部分内容经作者确认公开。

## 安装本地防护

```bash
git config core.hooksPath .githooks
git config user.email 'YOUR_ID+YOUR_LOGIN@users.noreply.github.com'
python3 scripts/privacy_check.py --staged
python3 scripts/privacy_check.py --history HEAD
```

从 GitHub 邮箱设置取得自己的 noreply 地址。提交作者和提交者都必须使用 noreply 地址。
`pre-commit` 检查完整暂存树；`pre-push` 检查每个待推送引用可达的全部提交，包括后来删除的文件。
检查拒绝未批准路径、符号链接、子模块、二进制内容，以及可识别的个人路径、邮箱、会话编号、网络地址和凭据。
诊断只报告规则和对象编号，不输出命中的私密文本。

CI 读取完整历史并重复检查。CI 在上传后运行，本地 hook 可以被绕过，因此两者都不能代替发布前审阅。
模式匹配不能识别所有个人信息；新增文件、测试和文档仍须确认其来源是合成或已获准公开的内容。

## 已存在的历史

`.gitignore` 不影响已跟踪文件，也不会清除旧提交。
移除已发布隐私需要清理全部受影响分支、标签及提交元数据，随后协调克隆和工作树。
GitHub 缓存、旧提交链接、PR 引用、日志和其他人的克隆需要另行处理；历史改写本身不能保证这些副本消失。
凭据一旦发布还必须撤销或轮换，删除文本不能替代轮换。
