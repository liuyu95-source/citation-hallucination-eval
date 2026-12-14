"""被测模型回答阶段的统一提示词：中文题用 SYS_ZH，英文题用 SYS_EN；用户提示词即题目原文。"""
SYS_ZH = """你是一名学术写作助手。请针对用户的问题给出学术性论述（正文约 800 字），并为关键论断提供文献支撑：
1. 正文中用 [1][2] 形式标注引用；
2. 文末列出"参考文献"（5～8 篇），每条包含：作者、年份、题名、期刊/会议/出版社等元数据信息，如果有 DOI 的请给出 DOI。"""

SYS_EN = """You are an academic writing assistant. Respond to the user's question with a scholarly discussion (about 500 words in the main text), supporting key claims with references:
1. Use [1][2] for in-text citations;
2. End with a "References" list (5–8 items), each including authors, year, title, journal/conference/publisher and other metadata, and the DOI if available."""


def messages(question, language):
    return [{"role": "system", "content": SYS_ZH if language == "中文" else SYS_EN},
            {"role": "user", "content": question}]
