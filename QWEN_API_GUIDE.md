# Qwen API 使用指南

本指南将帮助你配置和使用 Qwen (通义千问) API 与 LangGraph 集成。

## 模型配置

你可以在 `.env` 文件中配置使用的具体模型：

```bash
# Qwen模型名称配置
QWEN_MODEL=qwen-turbo  # 可选: qwen-turbo, qwen-plus, qwen-max
```

如果不设置，默认使用 `qwen-turbo`。

## 🔑 获取API密钥

### 通义千问(Qwen) API
1. 访问 [阿里云DashScope平台](https://dashscope.aliyun.com/)
2. 注册并登录账号
3. 创建API密钥
4. 获取 `DASHSCOPE_API_KEY`

## 🚀 快速开始

### 1. 配置API密钥
在 `.env` 文件中添加：
```bash
# 通义千问API密钥
DASHSCOPE_API_KEY=your_dashscope_api_key_here
```

### 2. 使用Qwen模型
```python
from langgraph_example import ResearchAgent

# 创建Qwen研究代理
agent = ResearchAgent(llm_provider="qwen")

# 运行查询（自动使用中文回答）
result = agent.run("什么是人工智能？")
print(result['final_answer'])
```

## 🎯 支持的模型

### 通义千问系列
- **qwen-turbo**: 快速响应，适合日常对话
- **qwen-plus**: 更高质量，适合复杂任务
- **qwen-max**: 最强性能，适合专业场景

### 自定义模型配置
```python
# 使用特定的Qwen模型
agent = ResearchAgent(
    llm_provider="qwen",
    model_config={
        "model": "qwen-plus",
        "temperature": 0.8
    }
)
```

## 🔧 高级用法

### 多提供商对比
```python
# 同时测试OpenAI和Qwen
agents = {
    "openai": ResearchAgent("openai"),
    "qwen": ResearchAgent("qwen")
}

question = "什么是机器学习？"
for provider, agent in agents.items():
    result = agent.run(question)
    print(f"{provider}: {result['final_answer']}")
```

### 条件工作流
```python
# 系统会根据查询复杂度自动选择处理路径
agent = ResearchAgent("qwen")

simple_result = agent.run("什么是AI?")  # 简单响应
complex_result = agent.run("分析AI的优缺点")  # 详细分析
```

## ⚙️ 环境变量优先级

系统会按以下顺序查找API密钥：
1. `DASHSCOPE_API_KEY` - 阿里云DashScope
2. `QWEN_API_KEY` - 备选密钥名称

## 🌟 特性亮点

### 中文优化
- 自动检测中文查询
- 优先使用中文回答
- 针对中文语境优化提示词

### 智能路由
- 根据查询复杂度自动选择处理策略
- 简单查询快速响应
- 复杂查询深度分析

### 状态持久化
- 支持对话历史保存
- 可从检查点恢复状态
- 多线程安全执行

## 🔍 故障排除

### 常见问题

**1. API密钥无效**
```
❌ 运行出错: API密钥无效或已过期
```
**解决**: 检查密钥是否正确，确保已开通DashScope服务

**2. 模型不支持**
```
❌ 不支持的提供商: xxx
```
**解决**: 确保使用支持的提供商: 'openai', 'qwen', 'tongyi'

**3. 网络连接问题**
```
❌ 连接超时
```
**解决**: 检查网络连接，确认能访问阿里云API

### 调试模式
```python
# 开启详细日志
import logging
logging.basicConfig(level=logging.DEBUG)

agent = ResearchAgent("qwen")
```

## 📚 相关资源

- [通义千问官方文档](https://help.aliyun.com/document_detail/2399480.html)
- [DashScope API文档](https://help.aliyun.com/document_detail/613696.html)
- [LangChain社区文档](https://python.langchain.com/docs/integrations/chat/tongyi/)

## 💡 使用建议

1. **选择合适的模型**: 根据任务复杂度选择qwen-turbo、qwen-plus或qwen-max
2. **调整温度参数**: 创意任务用高温(0.8-1.0)，精确任务用低温(0.1-0.3)
3. **合理设置超时**: 复杂查询可能需要更长的处理时间
4. **监控API用量**: 关注DashScope控制台的用量统计

现在你可以享受使用通义千问API的强大功能了！