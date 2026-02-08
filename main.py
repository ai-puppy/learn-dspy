import os
import dspy
from dotenv import load_dotenv

load_dotenv()

lm = dspy.LM(
    "openai/deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    api_base="https://api.deepseek.com",
)
dspy.configure(lm=lm)


# --- Example: Compose two modules ---
# Task: Given a question, first brainstorm search queries, then answer using those queries.
class ResearchAnswer(dspy.Module):
    def __init__(self):
        # Step 1: LLM generates search queries from a question
        self.brainstorm = dspy.ChainOfThought("question -> queries: list[str]")
        # Step 2: LLM answers the question using those queries as context
        self.answer = dspy.ChainOfThought("question, queries -> answer")

    def forward(self, question):
        # Wire them: output of step 1 feeds into step 2
        queries = self.brainstorm(question=question).queries
        response = self.answer(question=question, queries=queries)
        return dspy.Prediction(queries=queries, answer=response.answer)


researcher = ResearchAnswer()
result = researcher(question="Why do leaves change color in autumn?")

print("Queries the LLM brainstormed:")
for q in result.queries:
    print(f"  - {q}")
print(f"\nFinal answer:\n{result.answer}")
