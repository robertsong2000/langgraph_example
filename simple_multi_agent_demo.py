#!/usr/bin/env python3
"""
LangGraph 简单多 Agent 演示
展示最基础的多 Agent 协作概念
"""

import os
from typing import TypedDict, Dict, Any
from langchain_community.chat_models import ChatTongyi
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver


# 简化状态定义
class SimpleState(TypedDict):
    task: str
    step1_result: str
    step2_result: str
    final_result: str


class SimpleMultiAgent:
    """简单的多 Agent 演示"""
    
    def __init__(self):
        # 初始化 Qwen
        qwen_api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
        if not qwen_api_key:
            raise ValueError("请设置 DASHSCOPE_API_KEY 或 QWEN_API_KEY 环境变量")
        
        self.llm = ChatTongyi(
            model="qwen-turbo",
            temperature=0.7,
            dashscope_api_key=qwen_api_key
        )
        
        # 创建工作流
        self.workflow = self._create_simple_workflow()
        self.app = self.workflow.compile(checkpointer=MemorySaver())
    
    def _create_simple_workflow(self) -> StateGraph:
        """创建简单工作流"""
        workflow = StateGraph(SimpleState)
        
        # 添加节点（Agent）
        workflow.add_node("research_agent", self._research_step)
        workflow.add_node("summary_agent", self._summary_step)
        
        # 设置入口和连接
        workflow.set_entry_point("research_agent")
        workflow.add_edge("research_agent", "summary_agent")
        workflow.add_edge("summary_agent", END)
        
        return workflow
    
    def _research_step(self, state: SimpleState) -> SimpleState:
        """研究步骤"""
        print("🔍 Agent 1 (研究员): 正在研究...")
        
        task = state["task"]
        prompt = f"请简要研究以下主题：{task}，提供3个关键要点。"
        
        try:
            response = self.llm.invoke(prompt)
            state["step1_result"] = response.content
            print("✅ 研究员完成")
        except Exception as e:
            print(f"❌ 研究员出错: {e}")
            state["step1_result"] = f"关于'{task}'的基础研究信息"
        
        return state
    
    def _summary_step(self, state: SimpleState) -> SimpleState:
        """总结步骤"""
        print("📝 Agent 2 (总结员): 正在总结...")
        
        research = state["step1_result"]
        task = state["task"]
        
        prompt = f"请总结以下研究内容：{research}，并给出关于'{task}'的结论。"
        
        try:
            response = self.llm.invoke(prompt)
            state["final_result"] = response.content
            print("✅ 总结员完成")
        except Exception as e:
            print(f"❌ 总结员出错: {e}")
            state["final_result"] = f"基于研究的结论：'{task}'很重要。"
        
        return state
    
    def run(self, task: str) -> Dict[str, Any]:
        """运行简单工作流"""
        print(f"\n🚀 开始处理任务: {task}")
        print("=" * 40)
        
        initial_state = SimpleState(
            task=task,
            step1_result="",
            step2_result="",
            final_result=""
        )
        
        final_state = self.app.invoke(initial_state, {"configurable": {"thread_id": "simple_demo"}})
        
        print("\n" + "=" * 40)
        print("🎉 工作流完成！")
        print(f"\n📊 最终结果:")
        print(final_state["final_result"])
        
        return final_state


def main():
    """主函数"""
    print("🤖 LangGraph 简单多 Agent 演示")
    print("=" * 50)
    
    try:
        system = SimpleMultiAgent()
        
        # 简单测试任务
        test_tasks = [
            "人工智能的发展现状",
            "远程办公的优势和挑战"
        ]
        
        for task in test_tasks:
            print(f"\n{'='*50}")
            system.run(task)
        
        print(f"\n{'='*50}")
        print("✨ 演示完成！")
        print("\n📝 这个简单演示展示了：")
        print("• 多个 Agent 的顺序协作")
        print("• 状态在 Agent 之间的传递")
        print("• 基本的错误处理")
        print("• 工作流的完整执行流程")
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")


if __name__ == "__main__":
    main()