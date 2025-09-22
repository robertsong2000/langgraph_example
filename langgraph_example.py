from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatTongyi  # 支持通义千问
import os
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 定义状态结构
class AgentState(TypedDict):
    messages: List[Dict[str, Any]]
    current_step: str
    research_data: Dict[str, Any]
    final_answer: str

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
            # 从环境变量获取模型名称，默认为 gpt-3.5-turbo
            model_name = os.getenv("OPENAI_MODEL", kwargs.get("model", "gpt-3.5-turbo"))
            return ChatOpenAI(
                model=model_name,
                temperature=kwargs.get("temperature", 0.7),
                api_key=os.getenv("OPENAI_API_KEY")
            )
        elif provider.lower() in ["qwen", "tongyi", "alibaba"]:
            # 从环境变量获取模型名称，默认为 qwen-turbo
            model_name = os.getenv("QWEN_MODEL", kwargs.get("model", "qwen-turbo"))
            # 支持通义千问(Qwen) API
            return ChatTongyi(
                model=model_name,
                temperature=kwargs.get("temperature", 0.7),
                api_key=os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
            )
        else:
            raise ValueError(f"不支持的提供商: {provider}")

# 创建LangGraph工作流
class ResearchAgent:
    def __init__(self, llm_provider="openai", model_config=None):
        """初始化研究代理
        
        Args:
            llm_provider: LLM提供商 ('openai', 'qwen')
            model_config: 模型配置字典
        """
        # 初始化LLM
        model_config = model_config or {}
        self.llm = LLMConfig.create_llm(llm_provider, **model_config)
        self.provider = llm_provider
        
        print(f"🤖 初始化研究代理，使用 {llm_provider.upper()} 模型")
        
        # 创建内存检查点用于状态持久化
        self.memory = MemorySaver()
        
        # 构建图
        self.graph = self._build_graph()
    
    def _build_graph(self):
        # 创建状态图
        workflow = StateGraph(AgentState)
        
        # 添加节点
        workflow.add_node("start_research", self.start_research)
        workflow.add_node("gather_information", self.gather_information)
        workflow.add_node("analyze_data", self.analyze_data)
        workflow.add_node("generate_response", self.generate_response)
        
        # 设置入口节点
        workflow.set_entry_point("start_research")
        
        # 添加边（定义执行流程）
        workflow.add_edge("start_research", "gather_information")
        workflow.add_edge("gather_information", "analyze_data")
        workflow.add_edge("analyze_data", "generate_response")
        workflow.add_edge("generate_response", END)
        
        # 编译图，添加内存检查点
        return workflow.compile(checkpointer=self.memory)
    
    def start_research(self, state: AgentState) -> AgentState:
        """开始研究阶段"""
        print("🔍 开始研究任务...")
        
        # 获取用户最新消息
        user_message = state["messages"][-1]["content"]
        
        # 更新当前步骤
        state["current_step"] = "research_started"
        
        # 添加研究开始的消息
        state["messages"].append({
            "role": "assistant",
            "content": f"我将帮你研究以下问题: {user_message}"
        })
        
        return state
    
    def gather_information(self, state: AgentState) -> AgentState:
        """信息收集阶段"""
        print("📚 正在收集相关信息...")
        
        user_message = state["messages"][0]["content"]
        
        # 根据提供商调整提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            prompt = f"请提供关于'{user_message}'的3个关键信息点，每个点用一句话概括。请用中文回答。"
        else:
            prompt = f"请提供关于'{user_message}'的3个关键信息点，每个点用一句话概括。"
        
        response = self.llm.invoke(prompt)
        information = response.content
        
        # 更新状态
        state["current_step"] = "information_gathered"
        state["research_data"]["raw_info"] = information
        
        state["messages"].append({
            "role": "assistant", 
            "content": f"收集到的信息:\n{information}"
        })
        
        return state
    
    def analyze_data(self, state: AgentState) -> AgentState:
        """数据分析阶段"""
        print("🧠 正在分析收集到的信息...")
        
        raw_info = state["research_data"]["raw_info"]
        
        # 根据提供商调整分析提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            analysis_prompt = f"基于以下信息:\n{raw_info}\n\n请分析这些信息的核心要点和关联性。请用中文回答。"
        else:
            analysis_prompt = f"基于以下信息:\n{raw_info}\n\n请分析这些信息的核心要点和关联性。"
        
        response = self.llm.invoke(analysis_prompt)
        analysis = response.content
        
        # 更新状态
        state["current_step"] = "data_analyzed"
        state["research_data"]["analysis"] = analysis
        
        state["messages"].append({
            "role": "assistant",
            "content": f"分析结果:\n{analysis}"
        })
        
        return state
    
    def generate_response(self, state: AgentState) -> AgentState:
        """生成最终回答"""
        print("✍️ 正在生成最终回答...")
        
        user_question = state["messages"][0]["content"]
        analysis = state["research_data"]["analysis"]
        
        # 根据提供商调整最终回答提示词
        if self.provider.lower() in ["qwen", "tongyi"]:
            final_prompt = f"""
            用户问题: {user_question}
            
            分析结果: {analysis}
            
            基于以上分析，请提供一个完整、准确、有用的中文回答。
            """
        else:
            final_prompt = f"""
            用户问题: {user_question}
            
            分析结果: {analysis}
            
            基于以上分析，请提供一个完整、准确、有用的回答。
            """
        
        response = self.llm.invoke(final_prompt)
        final_answer = response.content
        
        # 更新状态
        state["current_step"] = "response_generated"
        state["final_answer"] = final_answer
        
        state["messages"].append({
            "role": "assistant",
            "content": final_answer
        })
        
        return state
    
    def run(self, user_input: str, thread_id: str = "1"):
        """运行代理"""
        print(f"🚀 启动研究代理，处理用户输入: {user_input}")
        
        # 初始状态
        initial_state = {
            "messages": [{"role": "user", "content": user_input}],
            "current_step": "",
            "research_data": {},
            "final_answer": ""
        }
        
        # 配置检查点
        config = {"configurable": {"thread_id": thread_id}}
        
        # 执行图
        result = self.graph.invoke(initial_state, config)
        
        print(f"\n✅ 研究完成！")
        print(f"最终回答: {result['final_answer']}")
        
        return result

# 使用示例和高级功能演示
class AdvancedLangGraphExample:
    def __init__(self):
        # 支持多种LLM提供商，只初始化有API密钥的
        self.agents = {}
        
        # 检查OpenAI API密钥
        if os.getenv("OPENAI_API_KEY"):
            try:
                self.agents["openai"] = ResearchAgent("openai")
                print("✅ OpenAI 代理初始化成功")
            except Exception as e:
                print(f"❌ OpenAI 代理初始化失败: {e}")
        
        # 检查Qwen API密钥
        if os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY"):
            try:
                self.agents["qwen"] = ResearchAgent("qwen")
                print("✅ Qwen 代理初始化成功")
            except Exception as e:
                print(f"❌ Qwen 代理初始化失败: {e}")
        
        if not self.agents:
            raise ValueError("没有可用的API密钥！请设置 OPENAI_API_KEY 或 DASHSCOPE_API_KEY/QWEN_API_KEY")
    
    def demonstrate_multi_provider(self):
        """演示多提供商支持"""
        print("=== 多LLM提供商对比演示 ===\n")
        
        test_question = "什么是机器学习？"
        
        if len(self.agents) == 1:
            # 如果只有一个代理，直接演示
            provider = list(self.agents.keys())[0]
            agent = self.agents[provider]
            print(f"当前只有 {provider.upper()} 代理可用")
            try:
                result = agent.run(test_question, thread_id=f"demo_{provider}")
                print(f"状态: {result['current_step']}")
            except Exception as e:
                print(f"❌ {provider} 模型运行失败: {e}")
        else:
            # 多个代理的对比演示
            for provider, agent in self.agents.items():
                print(f"\n--- {provider.upper()} 模型回答 ---")
                try:
                    result = agent.run(test_question, thread_id=f"demo_{provider}")
                    print(f"状态: {result['current_step']}")
                except Exception as e:
                    print(f"❌ {provider} 模型运行失败: {e}")
    
    def demonstrate_basic_workflow(self):
        """演示基本工作流"""
        print("=== 基本LangGraph工作流演示 ===\n")
        
        # 使用Qwen模型进行演示
        qwen_agent = self.agents["qwen"]
        
        # 测试问题
        questions = [
            "什么是量子计算？",
            "机器学习在医疗领域的应用"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n--- 问题 {i}: {question} ---")
            result = qwen_agent.run(question, thread_id=str(i))
            
            # 显示状态变化
            print(f"\n状态变化轨迹:")
            print(f"初始状态 → {result['current_step']}")
            print(f"研究数据键: {list(result['research_data'].keys())}")
    
    def demonstrate_state_persistence(self):
        """演示状态持久化"""
        print("\n\n=== 状态持久化演示 ===\n")
        
        # 使用第一个可用的代理进行演示
        if not self.agents:
            print("❌ 没有可用的代理")
            return
            
        provider = list(self.agents.keys())[0]
        agent = self.agents[provider]
        
        print(f"使用 {provider.upper()} 模型进行状态持久化演示...")
        
        # 第一次运行
        print("第一次运行...")
        result1 = agent.run("人工智能的发展历程", thread_id="persistent_test")
        
        # 模拟恢复状态（在实际应用中，可以从检查点恢复）
        print("\n从检查点恢复状态...")
        # 这里可以加载之前保存的状态继续执行
    
    def demonstrate_conditional_workflow(self):
        """演示条件工作流"""
        print("\n\n=== 条件工作流演示 ===\n")
        
        # 创建条件工作流
        class ConditionalAgent:
            def __init__(self, llm_provider="qwen"):
                self.llm = LLMConfig.create_llm(llm_provider, temperature=0)
                self.graph = self._build_conditional_graph()
                self.provider = llm_provider
            
            def _build_conditional_graph(self):
                workflow = StateGraph(AgentState)
                
                # 添加节点
                workflow.add_node("classify_query", self.classify_query)
                workflow.add_node("simple_response", self.simple_response)
                workflow.add_node("complex_research", self.complex_research)
                workflow.add_node("final_output", self.final_output)
                
                # 设置入口
                workflow.set_entry_point("classify_query")
                
                # 添加条件边
                workflow.add_conditional_edges(
                    "classify_query",
                    self.route_based_on_complexity,
                    {
                        "simple": "simple_response",
                        "complex": "complex_research"
                    }
                )
                
                workflow.add_edge("simple_response", "final_output")
                workflow.add_edge("complex_research", "final_output")
                workflow.add_edge("final_output", END)
                
                return workflow.compile()
            
            def classify_query(self, state: AgentState) -> AgentState:
                query = state["messages"][0]["content"]
                
                # 简单分类逻辑
                complex_keywords = ["分析", "研究", "比较", "优缺点", "发展历程", "compare", "analyze"]
                is_complex = any(keyword in query.lower() for keyword in complex_keywords)
                
                state["research_data"]["query_type"] = "complex" if is_complex else "simple"
                return state
            
            def route_based_on_complexity(self, state: AgentState) -> str:
                return state["research_data"]["query_type"]
            
            def simple_response(self, state: AgentState) -> AgentState:
                query = state["messages"][0]["content"]
                
                if self.provider.lower() in ["qwen", "tongyi"]:
                    prompt = f"简单回答: {query}，请用中文回答。"
                else:
                    prompt = f"简单回答: {query}"
                
                response = self.llm.invoke(prompt)
                state["research_data"]["simple_answer"] = response.content
                return state
            
            def complex_research(self, state: AgentState) -> AgentState:
                # 复杂查询的详细处理
                query = state["messages"][0]["content"]
                
                if self.provider.lower() in ["qwen", "tongyi"]:
                    prompt = f"详细分析: {query}，请用中文提供深入分析。"
                else:
                    prompt = f"详细分析: {query}"
                
                response = self.llm.invoke(prompt)
                state["research_data"]["complex_answer"] = response.content
                return state
            
            def final_output(self, state: AgentState) -> AgentState:
                if state["research_data"]["query_type"] == "simple":
                    state["final_answer"] = state["research_data"]["simple_answer"]
                else:
                    state["final_answer"] = state["research_data"]["complex_answer"]
                return state
        
        # 测试条件工作流
        conditional_agent = ConditionalAgent("qwen")
        
        # 简单查询
        print("测试简单查询: '什么是AI?'")
        result_simple = conditional_agent.graph.invoke({
            "messages": [{"role": "user", "content": "什么是AI?"}],
            "current_step": "",
            "research_data": {},
            "final_answer": ""
        })
        print(f"查询类型: {result_simple['research_data']['query_type']}")
        print(f"回答: {result_simple['final_answer'][:100]}...")
        
        # 复杂查询  
        print("\n测试复杂查询: '分析AI的优缺点'")
        result_complex = conditional_agent.graph.invoke({
            "messages": [{"role": "user", "content": "分析AI的优缺点"}],
            "current_step": "",
            "research_data": {},
            "final_answer": ""
        })
        print(f"查询类型: {result_complex['research_data']['query_type']}")
        print(f"回答: {result_complex['final_answer'][:100]}...")

def main():
    """主函数"""
    print("🎯 LangGraph 学习示例 - 支持 OpenAI 和 Qwen API")
    print("=" * 60)
    
    # 创建示例实例
    example = AdvancedLangGraphExample()
    
    try:
        # 演示多提供商支持
        example.demonstrate_multi_provider()
        
        # 演示基本功能
        example.demonstrate_basic_workflow()
        
        # 演示状态持久化
        example.demonstrate_state_persistence()
        
        # 演示条件工作流
        example.demonstrate_conditional_workflow()
        
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        print("请确保已设置以下环境变量之一:")
        print("- OPENAI_API_KEY: 用于OpenAI模型")
        print("- DASHSCOPE_API_KEY 或 QWEN_API_KEY: 用于通义千问模型")
        print("可以创建 .env 文件并添加相应的API密钥")

if __name__ == "__main__":
    main()