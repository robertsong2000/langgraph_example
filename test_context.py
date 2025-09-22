#!/usr/bin/env python3
"""测试上下文保存功能"""

import os
from dotenv import load_dotenv
from langgraph_example import ResearchAgent

# 加载环境变量
load_dotenv()

def test_context_persistence():
    """测试上下文持久化功能"""
    print("🧪 测试上下文保存功能")
    print("=" * 50)
    
    # 使用Qwen模型（因为你已经配置了Qwen API密钥）
    try:
        agent = ResearchAgent("qwen")
        print("✅ Qwen 代理创建成功")
    except Exception as e:
        print(f"❌ 代理创建失败: {e}")
        return
    
    # 第一次对话 - 使用线程ID "test_thread_1"
    print("\n--- 第一次对话 (线程ID: test_thread_1) ---")
    result1 = agent.run("什么是机器学习？", thread_id="test_thread_1")
    print(f"回答: {result1['final_answer'][:100]}...")
    
    # 第二次对话 - 同一个线程ID，应该能记住上下文
    print("\n--- 第二次对话 (同一线程) ---")
    print("问: 能详细解释一下吗？")  # 这个问题需要上下文
    result2 = agent.run("能详细解释一下吗？", thread_id="test_thread_1")
    print(f"回答: {result2['final_answer'][:100]}...")
    
    # 第三次对话 - 不同的线程ID，应该是全新的对话
    print("\n--- 第三次对话 (新线程ID: new_thread) ---")
    result3 = agent.run("什么是深度学习？", thread_id="new_thread")
    print(f"回答: {result3['final_answer'][:100]}...")
    
    print("\n✅ 上下文测试完成！")
    print("注意：由于使用的是内存保存，重启程序后上下文会丢失。")
    print("在生产环境中，可以使用数据库或其他持久化存储。")

if __name__ == "__main__":
    test_context_persistence()