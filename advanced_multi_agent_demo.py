#!/usr/bin/env python3
"""
LangGraph 高级多 Agent 系统演示
展示竞争、协作、条件路由等复杂多 Agent 模式
"""

import os
import json
import random
from typing import TypedDict, List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatTongyi  # 支持通义千问
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from datetime import datetime


# 状态定义
class AdvancedMultiAgentState(TypedDict):
    """高级多 Agent 系统状态"""
    task: str
    original_query: str
    agent_outputs: Dict[str, Any]
    final_decision: str
    confidence_score: float
    alternative_solutions: List[Dict[str, Any]]
    current_phase: str
    completed_agents: List[str]
    parallel_results: Dict[str, Any]
    evaluation_scores: Dict[str, float]
    best_solution: str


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


class AdvancedMultiAgentSystem:
    """高级多 Agent 协作与竞争系统"""
    
    def __init__(self, llm_provider="qwen", model_config=None):
        """初始化高级多Agent系统
        
        Args:
            llm_provider: LLM提供商 ('openai', 'qwen')
            model_config: 模型配置字典
        """
        # 初始化LLM
        model_config = model_config or {}
        try:
            self.llm = LLMConfig.create_llm(llm_provider, **model_config)
            self.provider = llm_provider
            print(f"✅ 使用 {llm_provider.upper()} 模型初始化高级多Agent系统")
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
            "creative_agent": {
                "name": "创意专家",
                "style": "创新思维，跳出框架",
                "color": "🎨",
                "strengths": ["创新", "发散思维", "创意方案"]
            },
            "analytical_agent": {
                "name": "分析专家", 
                "style": "数据分析，逻辑推理",
                "color": "🔬",
                "strengths": ["逻辑", "数据驱动", "风险评估"]
            },
            "practical_agent": {
                "name": "实践专家",
                "style": "务实可行，注重落地",
                "color": "⚙️",
                "strengths": ["可行性", "成本控制", "实施计划"]
            },
            "evaluator_agent": {
                "name": "评估专家",
                "style": "客观评估，综合判断",
                "color": "⚖️",
                "strengths": ["评估", "对比分析", "决策支持"]
            }
        }
        
        # 创建图
        self.workflow = self._create_advanced_workflow()
        self.app = self.workflow.compile(checkpointer=MemorySaver())
    
    def _create_advanced_workflow(self) -> StateGraph:
        """创建高级工作流图"""
        workflow = StateGraph(AdvancedMultiAgentState)
        
        # 添加节点（Agent）
        workflow.add_node("creative_agent", self._creative_agent)
        workflow.add_node("analytical_agent", self._analytical_agent)
        workflow.add_node("practical_agent", self._practical_agent)
        workflow.add_node("parallel_evaluation", self._parallel_evaluation)
        workflow.add_node("evaluator_agent", self._evaluator_agent)
        workflow.add_node("final_synthesis", self._final_synthesis)
        
        # 设置入口点
        workflow.set_entry_point("creative_agent")
        
        # 并行分支：三个专家同时工作
        workflow.add_edge("creative_agent", "parallel_evaluation")
        workflow.add_edge("analytical_agent", "parallel_evaluation")
        workflow.add_edge("practical_agent", "parallel_evaluation")
        
        # 评估和综合
        workflow.add_edge("parallel_evaluation", "evaluator_agent")
        workflow.add_edge("evaluator_agent", "final_synthesis")
        workflow.add_edge("final_synthesis", END)
        
        return workflow
    
    def _creative_agent(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """创意专家 Agent"""
        print(f"\n{self.agents['creative_agent']['color']} 创意专家开始工作...")
        
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            creative_prompt = f"""
            你是创意专家，擅长创新思维和跳出框架的解决方案。
            
            任务：{task}
            
            请提供：
            1. 3-5个创新解决方案
            2. 每个方案的独特之处
            3. 潜在的突破性价值
            4. 实施的关键要素
            
            风格：大胆创新，不拘一格，追求突破。请用中文回答。
            """
        else:
            creative_prompt = f"""
            你是创意专家，擅长创新思维和跳出框架的解决方案。
            
            任务：{task}
            
            请提供：
            1. 3-5个创新解决方案
            2. 每个方案的独特之处
            3. 潜在的突破性价值
            4. 实施的关键要素
            
            风格：大胆创新，不拘一格，追求突破。
            """
        
        response = self.llm.invoke(creative_prompt)
        
        state["agent_outputs"]["creative"] = {
            "solutions": response.content,
            "approach": "创新导向",
            "timestamp": datetime.now().isoformat()
        }
        state["completed_agents"].append("creative_agent")
        
        # 打印创意专家的详细输出
        print(f"\n💡 创意专家方案预览:")
        print(f"方案内容长度: {len(response.content)} 字符")
        print(f"方案预览: {response.content[:200]}..." if len(response.content) > 200 else f"完整方案: {response.content}")
        
        print(f"✅ 创意专家完成工作")
        return state
    
    def _analytical_agent(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """分析专家 Agent"""
        print(f"\n{self.agents['analytical_agent']['color']} 分析专家开始工作...")
        
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            analytical_prompt = f"""
            你是分析专家，擅长数据分析和逻辑推理。
            
            任务：{task}
            
            请提供：
            1. 基于数据的客观分析
            2. 成本效益评估
            3. 风险识别和量化
            4. 成功概率预测
            5. 关键指标和监控点
            
            风格：数据驱动，逻辑严谨，客观理性。请用中文回答。
            """
        else:
            analytical_prompt = f"""
            你是分析专家，擅长数据分析和逻辑推理。
            
            任务：{task}
            
            请提供：
            1. 基于数据的客观分析
            2. 成本效益评估
            3. 风险识别和量化
            4. 成功概率预测
            5. 关键指标和监控点
            
            风格：数据驱动，逻辑严谨，客观理性。
            """
        
        response = self.llm.invoke(analytical_prompt)
        
        state["agent_outputs"]["analytical"] = {
            "analysis": response.content,
            "approach": "数据导向",
            "timestamp": datetime.now().isoformat()
        }
        state["completed_agents"].append("analytical_agent")
        
        # 打印分析专家的详细输出
        print(f"\n📊 分析专家分析预览:")
        print(f"分析内容长度: {len(response.content)} 字符")
        print(f"分析预览: {response.content[:200]}..." if len(response.content) > 200 else f"完整分析: {response.content}")
        
        print(f"✅ 分析专家完成工作")
        return state
    
    def _practical_agent(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """实践专家 Agent"""
        print(f"\n{self.agents['practical_agent']['color']} 实践专家开始工作...")
        
        task = state["task"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            practical_prompt = f"""
            你是实践专家，擅长务实可行的解决方案。
            
            任务：{task}
            
            请提供：
            1. 最实用的解决方案
            2. 详细的实施步骤
            3. 资源需求评估
            4. 时间线和里程碑
            5. 潜在障碍和应对策略
            
            风格：务实可行，注重落地，操作性强。请用中文回答。
            """
        else:
            practical_prompt = f"""
            你是实践专家，擅长务实可行的解决方案。
            
            任务：{task}
            
            请提供：
            1. 最实用的解决方案
            2. 详细的实施步骤
            3. 资源需求评估
            4. 时间线和里程碑
            5. 潜在障碍和应对策略
            
            风格：务实可行，注重落地，操作性强。
            """
        
        response = self.llm.invoke(practical_prompt)
        
        state["agent_outputs"]["practical"] = {
            "implementation": response.content,
            "approach": "实践导向",
            "timestamp": datetime.now().isoformat()
        }
        state["completed_agents"].append("practical_agent")
        
        # 打印实践专家的详细输出
        print(f"\n⚙️ 实践专家实施预览:")
        print(f"实施内容长度: {len(response.content)} 字符")
        print(f"实施预览: {response.content[:200]}..." if len(response.content) > 200 else f"完整实施: {response.content}")
        
        print(f"✅ 实践专家完成工作")
        return state
    
    def _parallel_evaluation(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """并行评估节点"""
        print(f"\n📊 并行评估阶段...")
        
        # 收集三个专家的输出
        creative_output = state["agent_outputs"].get("creative", {})
        analytical_output = state["agent_outputs"].get("analytical", {})
        practical_output = state["agent_outputs"].get("practical", {})
        
        # 打印各专家的核心观点
        print(f"\n📋 各专家核心观点:")
        if creative_output:
            creative_content = creative_output.get("solutions", "")[:150]
            print(f"🎨 创意专家: {creative_content}..." if len(creative_content) > 20 else f"🎨 创意专家: {creative_content}")
        if analytical_output:
            analytical_content = analytical_output.get("analysis", "")[:150]
            print(f"🔬 分析专家: {analytical_content}..." if len(analytical_content) > 20 else f"🔬 分析专家: {analytical_content}")
        if practical_output:
            practical_content = practical_output.get("implementation", "")[:150]
            print(f"⚙️ 实践专家: {practical_content}..." if len(practical_content) > 20 else f"⚙️ 实践专家: {practical_content}")
        
        # 模拟评估分数（实际应用中可以用更复杂的评估逻辑）
        state["evaluation_scores"] = {
            "creative": random.uniform(0.7, 0.9),
            "analytical": random.uniform(0.8, 0.95),
            "practical": random.uniform(0.75, 0.9)
        }
        
        # 生成备选方案
        state["alternative_solutions"] = [
            {
                "type": "创新方案",
                "content": "基于创意专家的创新解决方案",
                "score": state["evaluation_scores"]["creative"],
                "pros": ["突破性强", "差异化优势"],
                "cons": ["风险较高", "实施复杂"]
            },
            {
                "type": "分析方案",
                "content": "基于数据分析的最优解决方案",
                "score": state["evaluation_scores"]["analytical"],
                "pros": ["数据支撑", "风险可控"],
                "cons": ["创新性不足", "可能保守"]
            },
            {
                "type": "实践方案",
                "content": "基于实施可行性的务实方案",
                "score": state["evaluation_scores"]["practical"],
                "pros": ["易于实施", "成本可控"],
                "cons": ["创新性一般", "竞争优势有限"]
            }
        ]
        
        print(f"✅ 并行评估完成")
        return state
    
    def _evaluator_agent(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """评估专家 Agent"""
        print(f"\n{self.agents['evaluator_agent']['color']} 评估专家开始工作...")
        
        alternatives = state["alternative_solutions"]
        task = state["task"]
        
        # 选择最佳方案
        best_solution = max(alternatives, key=lambda x: x["score"])
        
        print(f"\n🎯 推荐方案: {best_solution['type']}方案")
        print(f"📈 置信度评分: {best_solution['score']}")
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            evaluation_prompt = f"""
            你是评估专家，负责客观评估和综合判断。
            
            任务：{task}
            
            备选方案：
            {json.dumps(alternatives, ensure_ascii=False, indent=2)}
            
            最佳方案：{json.dumps(best_solution, ensure_ascii=False, indent=2)}
            
            请提供：
            1. 各方案详细评估
            2. 选择最佳方案的理由
            3. 综合建议
            4. 实施建议
            5. 风险提示
            
            风格：客观公正，综合考量，专业判断。请用中文回答。
            """
        else:
            evaluation_prompt = f"""
            你是评估专家，负责客观评估和综合判断。
            
            任务：{task}
            
            备选方案：
            {json.dumps(alternatives, ensure_ascii=False, indent=2)}
            
            最佳方案：{json.dumps(best_solution, ensure_ascii=False, indent=2)}
            
            请提供：
            1. 各方案详细评估
            2. 选择最佳方案的理由
            3. 综合建议
            4. 实施建议
            5. 风险提示
            
            风格：客观公正，综合考量，专业判断。
            """
        
        response = self.llm.invoke(evaluation_prompt)
        
        state["final_decision"] = response.content
        state["best_solution"] = best_solution["type"]
        state["confidence_score"] = best_solution["score"]
        state["completed_agents"].append("evaluator_agent")
        
        # 打印评估专家的详细评估结果
        print(f"\n📋 评估专家详细评估:")
        print(f"评估内容长度: {len(response.content)} 字符")
        print(f"评估预览: {response.content[:300]}..." if len(response.content) > 300 else f"完整评估: {response.content}")
        
        print(f"✅ 评估专家完成工作")
        return state
    
    def _final_synthesis(self, state: AdvancedMultiAgentState) -> AdvancedMultiAgentState:
        """最终综合节点"""
        print(f"\n🔄 最终综合阶段...")
        
        # 综合所有信息生成最终输出
        synthesis_prompt = f"""
        请基于以下信息生成最终的综合报告：
        
        原始任务：{state["task"]}
        
        各专家输出：
        {json.dumps(state["agent_outputs"], ensure_ascii=False, indent=2)}
        
        评估结果：
        {state["final_decision"]}
        
        最佳方案：{state["best_solution"]}
        置信度：{state["confidence_score"]:.2f}
        
        请生成一份结构清晰、内容完整的最终报告。
        """
        
        try:
            response = self.llm.invoke(synthesis_prompt)
            state["final_report"] = response.content
            print(f"✅ 最终综合报告生成成功")
            print(f"📄 最终报告长度: {len(response.content)} 字符")
            print(f"报告预览: {response.content[:200]}..." if len(response.content) > 200 else f"完整报告: {response.content}")
        except Exception as e:
            print(f"⚠️ 最终综合报告生成失败: {e}")
            # 使用备用方案生成报告
            state["final_report"] = f"""# {state["task"]}

## 推荐方案
{state["best_solution"]} (置信度: {state["confidence_score"]:.2f})

## 评估结果
{state["final_decision"][:500]}..."""  # 限制长度避免过长
            print(f"📄 使用备用方案生成报告，长度: {len(state['final_report'])} 字符")
        
        print(f"✅ 最终综合完成")
        return state
    
    def run_advanced_task(self, task: str, thread_id: str = "advanced_demo") -> Dict[str, Any]:
        """运行高级多 Agent 任务"""
        print(f"\n🚀 开始执行高级多 Agent 任务：{task}")
        print("=" * 60)
        
        # 初始状态
        initial_state = AdvancedMultiAgentState(
            task=task,
            original_query=task,
            agent_outputs={},
            final_decision="",
            confidence_score=0.0,
            alternative_solutions=[],
            current_phase="initial",
            completed_agents=[],
            parallel_results={},
            evaluation_scores={},
            best_solution="",
            final_report=""
        )
        
        # 运行工作流
        config = {"configurable": {"thread_id": thread_id}}
        final_state = self.app.invoke(initial_state, config)
        
        print("\n" + "=" * 60)
        print("🎉 高级多 Agent 任务完成！")
        
        # 将状态转换为字典格式
        result = {
            "final_solution": final_state.get("final_report", ""),
            "alternatives": final_state.get("alternative_solutions", []),
            "best_solution": final_state.get("best_solution", ""),
            "confidence_score": final_state.get("confidence_score", 0.0),
            "evaluation_scores": final_state.get("evaluation_scores", {}),
            "final_report": final_state.get("final_report", "")
        }
        
        return result
    
    def print_detailed_results(self, result: Dict[str, Any]):
        """打印详细结果"""
        print(f"\n📊 详细结果分析：")
        print("-" * 40)
        
        print(f"\n🎯 最佳方案: {result.get('best_solution', '未知')}")
        print(f"📈 置信度评分: {result.get('confidence_score', 0):.2f}")
        
        print(f"\n📋 各方案评分:")
        evaluation_scores = result.get('evaluation_scores', {})
        for agent_type, score in evaluation_scores.items():
            print(f"  {agent_type.capitalize()}: {score:.2f}")
        
        print(f"\n📄 最终报告:")
        print("-" * 30)
        final_report = result.get('final_report', '')
        if final_report and final_report.strip() and len(final_report.strip()) > 10:
            print(final_report)
        else:
            print("最终报告生成中...")
            # 如果最终报告为空，显示评估结果作为备选
            final_decision = result.get('final_solution', '')
            if final_decision and len(final_decision.strip()) > 10:
                print("\n📋 评估结果:")
                print(final_decision[:500] + "..." if len(final_decision) > 500 else final_decision)
            else:
                print("\n📋 基础结果:")
                print(f"任务: {result.get('task', '未知任务')}")
                print(f"最佳方案: {result.get('best_solution', '未知')}")
                print(f"置信度: {result.get('confidence_score', 0):.2f}")


def main():
    """主函数演示"""
    print("🤖 LangGraph 高级多 Agent 系统演示")
    print("=" * 60)
    
    # 优先使用 Qwen API
    if os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY"):
        try:
            system = AdvancedMultiAgentSystem(llm_provider="qwen")
            print("✅ 使用 Qwen API 运行高级多 Agent 系统")
        except Exception as e:
            print(f"⚠️ Qwen API 初始化失败: {e}")
            # 回退到 OpenAI
            if os.getenv("OPENAI_API_KEY"):
                try:
                    system = AdvancedMultiAgentSystem(llm_provider="openai")
                    print("✅ 回退到 OpenAI API 运行高级多 Agent 系统")
                except Exception as e2:
                    print(f"❌ OpenAI API 也初始化失败: {e2}")
                    return
            else:
                print("❌ 请设置 DASHSCOPE_API_KEY 或 QWEN_API_KEY 环境变量")
                return
    # 检查 OpenAI API 密钥
    elif os.getenv("OPENAI_API_KEY"):
        try:
            system = AdvancedMultiAgentSystem(llm_provider="openai")
            print("✅ 使用 OpenAI API 运行高级多 Agent 系统")
        except Exception as e:
            print(f"❌ OpenAI API 初始化失败: {e}")
            return
    else:
        print("❌ 请设置 DASHSCOPE_API_KEY、QWEN_API_KEY 或 OPENAI_API_KEY 环境变量")
        return
    
    # 测试任务
    test_tasks = [
        "设计一个创新的在线教育平台，结合AI技术提升学习效果",
        "制定一个可持续发展的城市交通管理方案",
        "开发一个面向中小企业的数字化转型解决方案"
    ]
    
    for i, task in enumerate(test_tasks, 1):
        print(f"\n{'='*60}")
        print(f"📋 高级任务 {i}: {task}")
        print(f"{'='*60}")
        
        try:
            # 运行任务
            result = system.run_advanced_task(task, thread_id=f"advanced_task_{i}")
            
            # 打印详细结果
            system.print_detailed_results(result)
            
        except Exception as e:
            print(f"❌ 任务执行失败: {e}")
    
    print(f"\n{'='*60}")
    print("✨ 所有高级演示任务完成！")
    print("\n📝 高级多 Agent 系统特点：")
    print("• 并行协作：多个 Agent 同时工作，提高效率")
    print("• 竞争机制：不同 Agent 提供不同视角的方案")
    print("• 智能评估：专门的评估 Agent 进行客观判断")
    print("• 动态路由：根据评估结果选择最佳方案")
    print("• 置信度评分：为每个方案提供量化评估")
    print("• 综合优化：最终综合所有信息生成最优解")


if __name__ == "__main__":
    main()