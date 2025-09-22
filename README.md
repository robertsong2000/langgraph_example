# LangGraph 学习示例项目

这个项目提供了一个完整的LangGraph学习示例，展示了如何使用LangGraph构建有状态的大模型工作流。

## 项目结构

```
langgraph_example/
├── langgraph_example.py      # 主要的示例代码
├── simple_example.py           # 简化版示例
├── test_context.py             # 上下文保存测试
├── enhanced_context_demo.py    # 增强版上下文演示
├── simple_multi_agent_demo.py    # 简单多Agent演示
├── multi_agent_qwen_demo.py    # 多Agent系统演示(Qwen版)
├── multi_agent_demo.py         # 多Agent系统演示(OpenAI版)
├── advanced_multi_agent_demo.py # 高级多Agent演示
├── LANGGRAPH_LANGCHAIN_GUIDE.md # LangGraph与LangChain关系指南
└── MULTI_AGENT_GUIDE.md        # 多Agent系统实现指南
├── requirements.txt          # 项目依赖
├── README.md                # 项目说明
├── .env.example             # 环境变量示例
├── .gitignore              # Git忽略文件
└── QWEN_API_GUIDE.md      # Qwen API使用指南
```

## 功能特性

### 1. 基本工作流演示
- **状态管理**: 使用TypedDict定义状态结构
- **节点设计**: 展示start_research → gather_information → analyze_data → generate_response的完整流程
- **状态持久化**: 使用MemorySaver实现状态检查点

### 2. 高级功能
- **条件分支**: 根据查询复杂度自动选择处理路径
- **异步执行**: 支持并发处理多个任务
- **错误处理**: 内置重试和回滚机制

### 3. 核心概念示例
- **状态(State)**: 共享数据结构，保存对话历史、工具调用结果等
- **节点(Node)**: 代表具体操作，接收当前状态作为输入
- **边(Edge)**: 连接节点并确定执行流程
- **有向无环图(DAG)**: 支持复杂的执行路径和逻辑关系

## 安装和运行

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置环境变量
创建 `.env` 文件并添加你的API密钥：

**OpenAI 用户:**
```
OPENAI_API_KEY=your_openai_api_key_here
# 可选：指定模型名称 (默认: gpt-3.5-turbo)
OPENAI_MODEL=gpt-3.5-turbo
```

**通义千问(Qwen) 用户:**
```
# 可以访问 https://dashscope.aliyun.com/ 获取API密钥
DASHSCOPE_API_KEY=your_dashscope_api_key_here
# 可选：指定模型名称 (默认: qwen-turbo)
QWEN_MODEL=qwen-turbo
```

**支持的模型：**
- **OpenAI**: gpt-3.5-turbo, gpt-4, gpt-4-turbo, gpt-4o 等
- **Qwen**: qwen-turbo, qwen-plus, qwen-max 等

### 运行示例
```bash
# 运行完整示例（支持OpenAI和Qwen）
python langgraph_example.py

# 运行简化版示例（仅Qwen）
python simple_example.py

# 运行上下文保存测试
python test_context.py

# 运行增强版上下文演示
python enhanced_context_demo.py

# 运行简单多Agent演示
python simple_multi_agent_demo.py

# 运行完整多Agent演示（Qwen版）
python multi_agent_qwen_demo.py

# 多Agent系统演示
python multi_agent_qwen_demo.py
```

## 使用示例

### 基本使用
```python
from langgraph_example import ResearchAgent

# 创建代理
agent = ResearchAgent()

# 运行查询
result = agent.run("什么是量子计算？")
print(result['final_answer'])
```

### 条件工作流
```python
# 系统会根据查询复杂度自动选择处理路径
simple_result = agent.run("什么是AI？")  # 简单响应
complex_result = agent.run("分析AI的优缺点")  # 详细分析
```

### 上下文保存测试
项目提供了测试脚本来演示上下文保存功能：

```bash
# 基础上下文测试
python test_context.py

# 增强版上下文演示（多轮对话、多线程）
python enhanced_context_demo.py
```

测试文件说明：
- **test_context.py**: 基础上下文保存功能测试
- **enhanced_context_demo.py**: 增强版演示，展示多轮对话和多线程独立上下文

## 核心优势

1. **状态持久化**: 自动维护任务执行过程中的上下文状态
2. **灵活编排**: 支持条件分支、循环、并行等控制流
3. **容错机制**: 内置错误重试、回滚策略
4. **可视化调试**: 自动生成执行流程图
5. **异步执行**: 提高系统响应速度和效率
6. **上下文管理**: 支持多线程独立上下文和对话历史保存
7. **多Agent系统**: 支持构建协作式和竞争式多Agent工作流

## 适用场景

- 需要复杂决策流程的应用
- 迭代优化和多步骤规划
- 构建多智能体系统
- ReAct模式的实现
- 长对话管理

## 学习要点

1. **状态设计**: 如何定义和管理复杂的状态结构
2. **节点编排**: 如何设计节点间的依赖关系
3. **条件逻辑**: 如何实现动态的执行路径
4. **错误处理**: 如何构建健壮的容错机制
5. **性能优化**: 如何提高工作流的执行效率
6. **上下文管理**: 如何实现对话历史的保存和恢复
7. **多Agent协作**: 如何设计和实现多Agent协作系统

## 扩展建议

1. **添加更多节点类型**: 如数据库查询、API调用、文件处理等
2. **实现循环结构**: 支持迭代优化和反馈机制
3. **集成外部工具**: 添加搜索引擎、数据库、计算工具等
4. **多智能体协作**: 实现多个代理的协调工作
5. **监控和日志**: 添加详细的执行日志和性能监控
6. **持久化存储**: 将上下文保存到数据库，支持长期记忆
7. **智能Agent网络**: 构建自主协作的智能Agent生态系统

## 注意事项

- 确保API密钥的安全性
- 合理设置状态结构的大小
- 注意处理长时间运行的任务
- 考虑并发执行的资源限制

这个项目为你提供了LangGraph的核心概念和实践示例，帮助你快速理解和应用这个强大的框架。