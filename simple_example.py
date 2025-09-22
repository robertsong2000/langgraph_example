# LangGraph 快速开始示例
# 这个示例展示了LangGraph的基本用法，适合初学者快速上手。

from typing import TypedDict
from langgraph.graph import StateGraph, END

# 1. 定义状态结构
class SimpleState(TypedDict):
    message: str
    count: int
    result: str

# 2. 创建节点函数
def start_node(state: SimpleState) -> SimpleState:
    print(f"开始处理: {state['message']}")
    state['count'] = 0
    return state

def process_node(state: SimpleState) -> SimpleState:
    state['count'] += 1
    state['result'] = f"处理次数: {state['count']}"
    print(f"处理中... {state['result']}")
    return state

def end_node(state: SimpleState) -> SimpleState:
    state['result'] = f"最终{state['result']}"
    print(f"完成: {state['result']}")
    return state

# 3. 构建图
workflow = StateGraph(SimpleState)

# 添加节点
workflow.add_node("start", start_node)
workflow.add_node("process", process_node)
workflow.add_node("end", end_node)

# 设置入口和边
workflow.set_entry_point("start")
workflow.add_edge("start", "process")
workflow.add_edge("process", "end")
workflow.add_edge("end", END)

# 编译图
app = workflow.compile()

# 4. 运行图
if __name__ == "__main__":
    initial_state = {
        "message": "Hello LangGraph!",
        "count": 0,
        "result": ""
    }

    result = app.invoke(initial_state)
    print(f"最终结果: {result}")


# 核心概念
# 1. 状态(State): 工作流中的共享数据
# 2. 节点(Node): 处理函数，接收和返回状态
# 3. 边(Edge): 连接节点的路径
# 4. 图(Graph): 节点和边的集合

# 运行步骤
# 1. 定义状态结构
# 2. 创建节点函数
# 3. 构建图并连接节点
# 4. 编译和运行图

# 这个简单示例帮助你理解LangGraph的基本工作原理！