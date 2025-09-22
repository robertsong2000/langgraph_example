#!/usr/bin/env python3
"""增强版上下文保存演示 - 展示多轮对话的上下文记忆"""

import os
from dotenv import load_dotenv
from langgraph_example import ResearchAgent

# 加载环境变量
load_dotenv()

def enhanced_context_demo():
    """增强版上下文演示"""
    print("🧠 增强版上下文保存演示")
    print("=" * 60)
    print("这个演示将展示LangGraph如何保存和利用对话上下文\n")
    
    try:
        # 创建代理
        agent = ResearchAgent("qwen")
        print("✅ 代理创建成功")
    except Exception as e:
        print(f"❌ 代理创建失败: {e}")
        return
    
    # 演示1: 同一主题的连续对话
    print("\n" + "="*60)
    print("📚 演示1: 同一主题的连续对话")
    print("="*60)
    
    thread_id = "continuous_demo"
    
    # 第一轮 - 基础问题
    print("\n🔍 问题1: 什么是人工智能？")
    result1 = agent.run("什么是人工智能？", thread_id=thread_id)
    print(f"💡 回答: {result1['final_answer'][:150]}...")
    
    # 第二轮 - 相关问题，需要上下文
    print("\n🔍 问题2: 它有哪些主要分支？")  # "它"指代AI
    result2 = agent.run("它有哪些主要分支？", thread_id=thread_id)
    print(f"💡 回答: {result2['final_answer'][:150]}...")
    
    # 第三轮 - 深入问题
    print("\n🔍 问题3: 哪个分支目前应用最广泛？")  # 基于前面的回答
    result3 = agent.run("哪个分支目前应用最广泛？", thread_id=thread_id)
    print(f"💡 回答: {result3['final_answer'][:150]}...")
    
    # 演示2: 多线程独立对话
    print("\n" + "="*60)
    print("🔀 演示2: 多线程独立对话")
    print("="*60)
    
    # 线程A - 技术话题
    thread_a = "tech_thread"
    print(f"\n🧵 线程A ({thread_a}): 技术话题")
    
    print("\n🔍 问题: Python语言的特点是什么？")
    result_a1 = agent.run("Python语言的特点是什么？", thread_id=thread_a)
    print(f"💡 回答: {result_a1['final_answer'][:120]}...")
    
    print("\n🔍 问题: 它适合做什么类型的项目？")  # "它"指代Python
    result_a2 = agent.run("它适合做什么类型的项目？", thread_id=thread_a)
    print(f"💡 回答: {result_a2['final_answer'][:120]}...")
    
    # 线程B - 完全不同的话题
    thread_b = "history_thread"
    print(f"\n🧵 线程B ({thread_b}): 历史话题")
    
    print("\n🔍 问题: 中国古代四大发明是什么？")
    result_b1 = agent.run("中国古代四大发明是什么？", thread_id=thread_b)
    print(f"💡 回答: {result_b1['final_answer'][:120]}...")
    
    print("\n🔍 问题: 它们对世界有什么影响？")  # "它们"指代四大发明
    result_b2 = agent.run("它们对世界有什么影响？", thread_id=thread_b)
    print(f"💡 回答: {result_b2['final_answer'][:120]}...")
    
    # 演示3: 回到线程A，验证上下文连续性
    print(f"\n🧵 回到线程A ({thread_a}): 验证上下文连续性")
    print("\n🔍 问题: 相比其他语言，它的优势在哪里？")  # 仍然指代Python
    result_a3 = agent.run("相比其他语言，它的优势在哪里？", thread_id=thread_a)
    print(f"💡 回答: {result_a3['final_answer'][:120]}...")
    
    print("\n" + "="*60)
    print("✅ 上下文演示总结:")
    print("="*60)
    print("1. 📚 同一主题的连续对话中，模型能记住之前的讨论内容")
    print("2. 🔀 不同线程之间的对话完全独立，不会互相干扰")
    print("3. 🔄 回到之前的线程，上下文仍然保持连续")
    print("\n💡 这就是LangGraph状态持久化的强大功能！")
    print("💡 在实际应用中，你可以为每个用户、每个会话创建独立的线程ID")
    print("💡 实现真正的个性化、连续的智能对话体验！")

if __name__ == "__main__":
    enhanced_context_demo()