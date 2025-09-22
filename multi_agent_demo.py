#!/usr/bin/env python3
"""
LangGraph 多 Agent 系统演示
展示如何使用 LangGraph 实现协作式多 Agent 系统
"""

import os
import json
from typing import TypedDict, List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatTongyi  # 支持通义千问
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from datetime import datetime


# 状态定义
class MultiAgentState(TypedDict):
    """多 Agent 系统状态"""
    messages: List[dict]
    task: str
    research_data: Dict[str, Any]
    analysis_result: Dict[str, Any]
    final_report: str
    current_agent: str
    completed_agents: List[str]
    agent_outputs: Dict[str, Any]


# LLM配置类
class LLMConfig:
    """LLM配置类，支持多种API"""
    
    @staticmethod
    def create_llm(provider="openai", **kwargs):
        """创建LLM实例
        
        Args:
            provider: 提供商名称 ('openai', 'qwen', 'tongyi')
            **kwargs: 额外的配置参数
        """
        if provider.lower() == "openai":
            # 检查OpenAI API密钥
            openai_key = os.getenv("OPENAI_API_KEY")
            if not openai_key:
                raise ValueError("OPENAI_API_KEY 环境变量未设置")
            return ChatOpenAI(
                model=kwargs.get("model", "gpt-3.5-turbo"),
                temperature=kwargs.get("temperature", 0.7),
                api_key=openai_key
            )
        elif provider.lower() in ["qwen", "tongyi", "alibaba"]:
            # 检查Qwen API密钥
            qwen_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
            if not qwen_key:
                raise ValueError("DASHSCOPE_API_KEY 或 QWEN_API_KEY 环境变量未设置")
            # 支持通义千问(Qwen) API
            return ChatTongyi(
                model=kwargs.get("model", "qwen-turbo"),
                temperature=kwargs.get("temperature", 0.7),
                api_key=qwen_key
            )
        else:
            raise ValueError(f"不支持的提供商: {provider}")


class MultiAgentSystem:
    """多 Agent 协作系统"""
    
    def __init__(self, llm_provider="qwen", model_config=None):
        """初始化多Agent系统
        
        Args:
            llm_provider: LLM提供商 ('openai', 'qwen')
            model_config: 模型配置字典
        """
        # 初始化LLM
        model_config = model_config or {}
        try:
            self.llm = LLMConfig.create_llm(llm_provider, **model_config)
            self.provider = llm_provider
            print(f"✅ 使用 {llm_provider.upper()} 模型初始化多Agent系统")
        except ValueError as e:
            print(f"❌ {e}")
            # 尝试回退到其他提供商
            if llm_provider != "qwen":
                print("尝试使用Qwen模型...")
                try:
                    self.llm = LLMConfig.create_llm("qwen", **model_config)
                    self.provider = "qwen"
                    print("✅ 回退使用QWEN模型成功")
                except ValueError as e2:
                    print(f"❌ Qwen模型也无法使用: {e2}")
                    raise ValueError("没有可用的API密钥！请设置 OPENAI_API_KEY 或 DASHSCOPE_API_KEY/QWEN_API_KEY")
            else:
                raise
        
        # 定义 Agent 角色
        self.agents = {
            "researcher": {
                "name": "研究专家",
                "role": "负责收集和整理相关信息",
                "color": "🔍"
            },
            "analyst": {
                "name": "数据分析师", 
                "role": "负责分析和评估收集到的信息",
                "color": "📊"
            },
            "writer": {
                "name": "报告撰写员",
                "role": "负责整合所有信息并生成最终报告",
                "color": "📝"
            }
        }
        
        # 创建图
        self.workflow = self._create_workflow()
        self.app = self.workflow.compile(checkpointer=MemorySaver())
    
    def _create_workflow(self) -> StateGraph:
        """创建工作流图"""
        workflow = StateGraph(MultiAgentState)
        
        # 添加节点（Agent）
        workflow.add_node("researcher", self._research_agent)
        workflow.add_node("analyst", self._analysis_agent)
        workflow.add_node("writer", self._writing_agent)
        
        # 设置入口点
        workflow.set_entry_point("researcher")
        
        # 添加边：顺序执行
        workflow.add_edge("researcher", "analyst")
        workflow.add_edge("analyst", "writer")
        workflow.add_edge("writer", END)
        
        return workflow
    
    def _research_agent(self, state: MultiAgentState) -> MultiAgentState:
        """研究专家 Agent"""
        print(f"\n{self.agents['researcher']['color']} 研究专家开始工作...")
        
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            research_prompt = f"""
            你是一个专业的研究专家。请针对以下任务进行深入研究：
            
            任务：{task}
            
            请提供：
            1. 相关的背景信息
            2. 关键概念解释
            3. 相关的统计数据或事实
            4. 最新的发展趋势
            5. 相关的案例或例子
            
            要求：信息要准确、全面、有条理。请用中文回答。
            """
        else:
            research_prompt = f"""
            你是一个专业的研究专家。请针对以下任务进行深入研究：
            
            任务：{task}
            
            请提供：
            1. 相关的背景信息
            2. 关键概念解释
            3. 相关的统计数据或事实
            4. 最新的发展趋势
            5. 相关的案例或例子
            
            要求：信息要准确、全面、有条理。
            """
        
        response = self.llm.invoke(research_prompt)
        
        # 更新状态
        state["research_data"]["initial_research"] = response.content
        state["current_agent"] = "researcher"
        state["completed_agents"].append("researcher")
        state["agent_outputs"]["researcher"] = {
            "output": response.content,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"✅ 研究专家完成工作")
        return state
    
    def _analysis_agent(self, state: MultiAgentState) -> MultiAgentState:
        """数据分析师 Agent"""
        print(f"\n{self.agents['analyst']['color']} 数据分析师开始工作...")
        
        research_data = state["research_data"]["initial_research"]
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            analysis_prompt = f"""
            你是一个专业的数据分析师。请对以下研究数据进行深入分析：
            
            原始任务：{task}
            
            研究数据：
            {research_data}
            
            请提供分析：
            1. 数据质量评估
            2. 关键洞察和发现
            3. 趋势分析
            4. 潜在问题或风险
            5. 行动建议
            
            要求：分析要客观、深入、有数据支撑。请用中文回答。
            """
        else:
            analysis_prompt = f"""
            你是一个专业的数据分析师。请对以下研究数据进行深入分析：
            
            原始任务：{task}
            
            研究数据：
            {research_data}
            
            请提供分析：
            1. 数据质量评估
            2. 关键洞察和发现
            3. 趋势分析
            4. 潜在问题或风险
            5. 行动建议
            
            要求：分析要客观、深入、有数据支撑。
            """
        
        response = self.llm.invoke(analysis_prompt)
        
        # 更新状态
        state["analysis_result"]["data_analysis"] = response.content
        state["current_agent"] = "analyst"
        state["completed_agents"].append("analyst")
        state["agent_outputs"]["analyst"] = {
            "output": response.content,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"✅ 数据分析师完成工作")
        return state
    
    def _writing_agent(self, state: MultiAgentState) -> MultiAgentState:
        """报告撰写员 Agent"""
        print(f"\n{self.agents['writer']['color']} 报告撰写员开始工作...")
        
        research_data = state["research_data"]["initial_research"]
        analysis_data = state["analysis_result"]["data_analysis"]
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            writing_prompt = f"""
            你是一个专业的报告撰写员。请基于研究和分析结果，撰写一份综合报告：
            
            原始任务：{task}
            
            研究数据：
            {research_data}
            
            分析结果：
            {analysis_data}
            
            请撰写报告，包含：
            1. 执行摘要
            2. 背景介绍
            3. 研究发现
            4. 数据分析
            5. 结论和建议
            6. 参考资料
            
            要求：
            - 结构清晰，逻辑严密
            - 语言专业，表达准确
            - 内容全面，重点突出
            - 建议具体，可操作性强
            - 请用中文撰写
            """
        else:
            writing_prompt = f"""
            你是一个专业的报告撰写员。请基于研究和分析结果，撰写一份综合报告：
            
            原始任务：{task}
            
            研究数据：
            {research_data}
            
            分析结果：
            {analysis_data}
            
            请撰写报告，包含：
            1. 执行摘要
            2. 背景介绍
            3. 研究发现
            4. 数据分析
            5. 结论和建议
            6. 参考资料
            
            要求：
            - 结构清晰，逻辑严密
            - 语言专业，表达准确
            - 内容全面，重点突出
            - 建议具体，可操作性强
            """
        
        response = self.llm.invoke(writing_prompt)
        
        # 更新状态
        state["final_report"] = response.content
        state["current_agent"] = "writer"
        state["completed_agents"].append("writer")
        state["agent_outputs"]["writer"] = {
            "output": response.content,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"✅ 报告撰写员完成工作")
        return state
    
    def run_task(self, task: str, thread_id: str = "demo") -> Dict[str, Any]:
        """运行多 Agent 任务"""
        print(f"\n🚀 开始执行多 Agent 任务：{task}")
        print("=" * 50)
        
        # 初始状态
        initial_state = MultiAgentState(
            messages=[],
            task=task,
            research_data={},
            analysis_result={},
            final_report="",
            current_agent="",
            completed_agents=[],
            agent_outputs={}
        )
        
        # 运行工作流
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.app.invoke(initial_state, config)
        
        print("\n" + "=" * 50)
        print("🎉 多 Agent 任务完成！")
        
        return final_state
    
    def print_agent_outputs(self, state: Dict[str, Any]):
        """打印各 Agent 输出"""
        print(f"\n📋 各 Agent 输出摘要：")
        print("-" * 30)
        
        for agent_name, output_data in state["agent_outputs"].items():
            agent_info = self.agents[agent_name]
            print(f"\n{agent_info['color']} {agent_info['name']}:")
            print(f"时间: {output_data['timestamp']}")
            print(f"输出长度: {len(output_data['output'])} 字符")
            print(f"输出预览: {output_data['output'][:200]}...")


def main():
    """主函数演示"""
    print("🤖 LangGraph 多 Agent 系统演示")
    print("=" * 60)
    
    # 检查 API 密钥并创建系统
    try:
        # 优先使用Qwen模型
        system = MultiAgentSystem(llm_provider="qwen")
    except ValueError as e:
        print(f"❌ Qwen模型初始化失败: {e}")
        try:
            # 回退使用OpenAI模型
            print("尝试使用OpenAI模型...")
            system = MultiAgentSystem(llm_provider="openai")
        except ValueError as e2:
            print(f"❌ OpenAI模型也无法使用: {e2}")
            print("请设置以下环境变量之一:")
            print("- DASHSCOPE_API_KEY 或 QWEN_API_KEY: 用于通义千问模型")
            print("- OPENAI_API_KEY: 用于OpenAI模型")
            return
    
    # 测试任务
    test_tasks = [
        "分析人工智能在医疗行业的应用现状和未来趋势",
        "评估远程办公对企业生产力的影响",
        "研究区块链技术在供应链管理中的应用"
    ]
    
    for i, task in enumerate(test_tasks, 1):
        print(f"\n{'='*60}")
        print(f"📋 任务 {i}: {task}")
        print(f"{'='*60}")
        
        try:
            # 运行任务
            result = system.run_task(task, thread_id=f"task_{i}")
            
            # 打印最终报告
            print(f"\n📄 最终报告：")
            print("-" * 40)
            print(result["final_report"])
            
            # 打印 Agent 输出摘要
            system.print_agent_outputs(result)
            
        except Exception as e:
            print(f"❌ 任务执行失败: {e}")
    
    print(f"\n{'='*60}")
    print("✨ 所有演示任务完成！")
    print("\n📝 多 Agent 系统特点：")
    print("• 专业化分工：每个 Agent 负责特定领域")
    print("• 协作式工作：Agent 之间顺序协作")
    print("• 状态共享：通过状态对象共享信息")
    print("• 可扩展性：易于添加新的 Agent 节点")
    print("• 容错性：支持重试和错误处理")


if __name__ == "__main__":
    main()