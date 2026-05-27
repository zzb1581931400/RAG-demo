# RAG 示例资料

RAG 是 Retrieval-Augmented Generation 的缩写，通常译为检索增强生成。

一个基础 RAG 系统包含四个关键步骤：

1. 文档加载：读取 Markdown、txt、PDF、docx 等资料。
2. 文档切分：把长文档拆成适合 embedding 和模型上下文的片段。
3. 向量检索：把问题和文档片段映射到向量空间，检索最相关的片段。
4. 生成回答：把检索结果放入 Prompt，让大模型基于资料回答问题并给出来源。

本项目默认使用本地中文 embedding 模型 `BAAI/bge-small-zh-v1.5` 和 Chroma 向量库。
问答生成默认调用 Xiaomi MiMo OpenAI-compatible Chat API。

当资料不足以回答问题时，RAG 系统应该明确说明“资料中没有足够信息”，而不是编造答案。

